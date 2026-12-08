"""Regrade the public 32 Qwen3-4B completions for each unchanged audited DeepScaleR prompt.

Run with --prepared-dir (make_splits.py --deepscaler-audit output), --work-dir,
--out-dir, and DEEPSCALER_GRADER_PYTHON pointing to the pinned verifier environment.
Independent jobs may use distinct --shard-index values with a common --num-shards;
afterwards run once with --merge-only to publish both datasets. The JSONL evidence
records one grading status per original draw, in its published order.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import hf_hub_download
from scripts.as_v2 import make_splits

from open_instruct.deepscaler_grader import GRADER_VERSION, grade_response

RESPONSES_REPO = "mnoukhov/deepscaler-10k-qwen3-4b-base-32samples"
RESPONSES_REVISION = "20d86f4cf7d17b6b49c122693b2400e997d5198f"
SOURCE_FILES = {
    "train-00000-of-00002.parquet": "8d3230b16ed753a11f89728ba7c1a1a4aec9f09342159c1f2495ec9a1059104a",
    "train-00001-of-00002.parquet": "407ad593f80d419f8f89b6035aa4b635cedefa102ce7eff6956d9ad586994637",
}
SPLITS = ("train_pending_priors", "heldout_hard")
GENERATOR_COLUMNS = (
    "generator_model",
    "generator_chat_template",
    "generator_temperature",
    "generator_top_p",
    "generator_max_tokens",
)


def file_sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_sources(local_dir):
    paths = []
    for name, digest in SOURCE_FILES.items():
        path = (
            local_dir / name
            if local_dir is not None
            else Path(
                hf_hub_download(RESPONSES_REPO, f"data/{name}", repo_type="dataset", revision=RESPONSES_REVISION)
            )
        )
        if file_sha(path) != digest:
            raise ValueError(f"Corrupt or incompatible saved-response shard: {path}")
        paths.append(path)
    return paths


def read_inputs(prepared, paths):
    columns = [
        "messages",
        "ground_truth",
        "dataset",
        "pass_count",
        "pass_rate",
        "num_samples",
        *GENERATOR_COLUMNS,
        "source_split",
    ]
    raw = [row for path in paths for row in pq.read_table(path, columns=columns).to_pylist()]
    # The published quartile producer stable-sorts by descending pass_count. Keep the original
    # row order on ties to disambiguate repeated prompts with the same old pass count.
    order = sorted(range(len(raw)), key=lambda i: -raw[i]["pass_count"])
    source = Dataset.from_list([raw[i] for i in order])
    heldout_indices, _ = make_splits.select_heldout(source, 128, 0.03, 0.25, 0)
    audit = json.loads(make_splits.AUDIT.read_bytes())
    train, heldout = make_splits.audited_splits(source, set(heldout_indices), audit)
    findings = json.loads(make_splits.REFERENCE_FINDINGS.read_bytes())
    if (
        file_sha(make_splits.REFERENCE_FINDINGS) != make_splits.REFERENCE_FINDINGS_SHA256
        or findings["grader_version"] != GRADER_VERSION
        or findings["audit_sha256"] != file_sha(make_splits.AUDIT)
    ):
        raise ValueError("Reference findings differ from the pinned grading release")
    train = make_splits.exclude_failed_references(train, heldout, findings)
    tables, by_raw = {}, {}
    for split, expected in zip(SPLITS, (train, heldout), strict=True):
        table = pq.read_table(prepared / f"{split}.parquet")
        rows = table.to_pylist()
        if rows != expected.to_list():
            raise ValueError(f"{split} must match the audited, filtered release and original saved responses")
        tables[split] = table
        for row in rows:
            index = row["source_row_index"]
            by_raw[order[index]] = (split, index, row["ground_truth"], row["audit_change"])
    return raw, tables, by_raw


def replay_row(task):
    raw_index, split, index, label, change, original_count, completions = task
    if label.startswith('{"'):
        reference = json.loads(label)
        display = reference["answer"]
    else:
        reference = display = label
    gold = grade_response(r"\boxed{" + display + "}", reference)
    record = {
        "raw_row_index": raw_index,
        "source_row_index": index,
        "split": split,
        "audit_change": change,
        "original_pass_count": original_count,
        "gold_status": gold.status,
        "gold_reason": gold.reason,
        "grader_version": GRADER_VERSION,
        "response_revision": RESPONSES_REVISION,
        "effective_label": label,
    }
    if gold.status != "correct":
        return {**record, "status": "failed_gold_check"}
    if change in ("prompt", "prompt_and_reference"):
        return {**record, "status": "needs_generation"}
    if len(completions) != 32 or any(not isinstance(c, str) for c in completions):
        raise ValueError(f"Missing saved responses at raw row {raw_index}")
    grades = [grade_response(c, reference) for c in completions]
    statuses = [g.status for g in grades]
    reasons = dict(Counter(g.reason for g in grades if g.reward is None))
    if any(s not in ("correct", "wrong", "missing_final", "unresolved", "invalid_reference") for s in statuses):
        raise ValueError(f"Unexpected grader statuses at raw row {raw_index}: {statuses}")
    resolved = sum(g.reward is not None for g in grades)
    status = "replayed" if resolved and "invalid_reference" not in statuses else "unusable_reference_or_draws"
    return {
        **record,
        "status": status,
        "pass_count": statuses.count("correct"),
        "num_samples": resolved,
        "draw_statuses": statuses,
        "unresolved_reasons": reasons,
    }


def saved_matches(record, target):
    # raw_idx fixes the exact original model input. A changed input is never replayed.
    return (record["split"], record["source_row_index"], record["effective_label"], record["audit_change"]) == target


def replay(args, conn, sources, raw, by_raw):
    done = {
        i
        for i, data in conn.execute("select raw_idx,data from grades")
        if i in by_raw and saved_matches(json.loads(data), by_raw[i])
    }
    pending = {i for i in by_raw.keys() - done if i % args.num_shards == args.shard_index}
    if not pending:
        return
    first = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path in sources:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["completions"]):
                jobs = []
                for i in range(len(batch)):
                    idx = first + i
                    if idx not in pending:
                        continue
                    split, source_index, label, change = by_raw[idx]
                    responses = [] if change in ("prompt", "prompt_and_reference") else batch.column(0)[i].as_py()
                    jobs.append((idx, split, source_index, label, change, raw[idx]["pass_count"], responses))
                first += len(batch)
                if jobs:
                    for record in pool.map(replay_row, jobs):
                        conn.execute(
                            "insert or replace into grades values (?, ?)",
                            (record["raw_row_index"], json.dumps(record)),
                        )
                    conn.commit()
                    print(f"Processed through raw row {first} of {len(raw)}", flush=True)


def publish(args, conn, tables, raw, by_raw):
    records = {
        i: record
        for i, s in conn.execute("select raw_idx,data from grades")
        if i in by_raw and saved_matches((record := json.loads(s)), by_raw[i])
    }
    if records.keys() != by_raw.keys():
        raise ValueError(f"Incomplete replay: {len(records)} of {len(by_raw)} audited rows have records")
    by_source = {r["source_row_index"]: r for r in records.values()}
    failures = [
        r
        for r in by_source.values()
        if r["status"]
        != ("needs_generation" if r["audit_change"] in ("prompt", "prompt_and_reference") else "replayed")
    ]
    if failures:
        path = args.work_dir / "replay_failures.json"
        path.write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n")
        raise ValueError(f"{len(failures)} retained rows failed gold or response checks; see {path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as temp:
        staging = Path(temp)
        for split, table in tables.items():
            rows = table.to_pylist()
            for row in rows:
                rec = by_source[row["source_row_index"]]
                src = raw[rec["raw_row_index"]]
                valid = rec["status"] == "replayed"
                row["prior_replay_status"] = rec["status"]
                row["prior_grader"] = GRADER_VERSION if valid else None
                row["prior_source"] = "archived" if valid else None
                row["prior_draws"] = len(rec["draw_statuses"]) if "draw_statuses" in rec else None
                row["prior_raw_row_index"] = rec["raw_row_index"]
                row["prior_original_pass_count"] = rec["original_pass_count"]
                row["prior_unresolved"] = 32 - rec["num_samples"] if "num_samples" in rec else None
                row["pass_count"] = rec["pass_count"] if valid else None
                row["num_samples"] = rec["num_samples"] if valid else None
                row["pass_rate"] = f"{rec['pass_count']}/{rec['num_samples']}" if valid else None
                for k in GENERATOR_COLUMNS:
                    row[k] = src[k] if valid else None
            pq.write_table(pa.Table.from_pylist(rows), staging / f"{split}.parquet")
        summary = {
            "grader_version": GRADER_VERSION,
            "responses_dataset": RESPONSES_REPO,
            "responses_revision": RESPONSES_REVISION,
            "input_shards_sha256": SOURCE_FILES,
            "row_statuses": dict(Counter(r["status"] for r in records.values())),
            "draw_statuses": dict(Counter(s for r in records.values() for s in r.get("draw_statuses", []))),
            "pass_count_delta_histogram": dict(
                sorted(
                    Counter(
                        r["pass_count"] - r["original_pass_count"]
                        for r in records.values()
                        if r["status"] == "replayed"
                    ).items()
                )
            ),
            "splits": {},
        }
        for split in tables:
            rows = [r for r in by_source.values() if r["split"] == split]
            runs = [r for r in rows if r["status"] == "replayed"]
            summary["splits"][split] = {
                "rows": len(rows),
                "replayed": len(runs),
                "published_correct": sum(r["original_pass_count"] for r in runs),
                "draw_statuses": dict(Counter(s for r in runs for s in r["draw_statuses"])),
                "unresolved_reasons": dict(sum((Counter(r["unresolved_reasons"]) for r in runs), Counter())),
            }
        with (staging / "replay_evidence.jsonl").open("w") as f:
            for idx in sorted(by_source):
                print(json.dumps(by_source[idx], sort_keys=True), file=f)
        hashes = {p.name: file_sha(p) for p in sorted(staging.iterdir())}
        summary["files_sha256"] = hashes.copy()
        manifest = "replay_summary.json"
        (staging / manifest).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        hashes[manifest] = file_sha(staging / manifest)
        changed = [
            name
            for name, sha in hashes.items()
            if not ((args.out_dir / name).exists() and file_sha(args.out_dir / name) == sha)
        ]
        if changed:
            # A reader can require this manifest and verify its payload hashes. Publish it last.
            (args.out_dir / manifest).unlink(missing_ok=True)
            for name in changed:
                if name != manifest:
                    os.replace(staging / name, args.out_dir / name)
            os.replace(staging / manifest, args.out_dir / manifest)
    print(json.dumps(summary, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prepared-dir", "work-dir", "out-dir"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument(
        "--responses-dir", type=Path, help="Optional directory containing both pinned public Parquet shards"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error("Expected positive workers and 0 <= shard-index < num-shards")
    if args.out_dir.resolve() == args.prepared_dir.resolve():
        p.error("Use separate input and output directories")
    sources = get_sources(args.responses_dir)
    raw, tables, by_raw = read_inputs(args.prepared_dir, sources)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    identity = json.dumps([GRADER_VERSION, RESPONSES_REVISION, 2])
    with sqlite3.connect(args.work_dir / "replay.sqlite", timeout=120) as conn:
        conn.execute("create table if not exists identity (id integer primary key, value text not null)")
        conn.execute("create table if not exists grades (raw_idx integer primary key, data text not null)")
        conn.execute("insert or ignore into identity values (1,?)", (identity,))
        if conn.execute("select value from identity where id=1").fetchone()[0] != identity:
            raise ValueError("Replay journal belongs to another grader or source release; use a new work directory")
        conn.commit()
        if not args.merge_only:
            replay(args, conn, sources, raw, by_raw)
        if args.merge_only or args.num_shards == 1:
            publish(args, conn, tables, raw, by_raw)


if __name__ == "__main__":
    main()
