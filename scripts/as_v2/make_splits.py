"""Split a prior-annotated RLVR dataset into a training file and a held-out "hard but solvable" eval file.

The held-out file is the early-signal eval for AS-v2: prompts the base model solves rarely but not never. That is
where retries and subsampling should matter most, and with K eval samples per prompt its pass rate is measured
precisely (128 prompts x 32 samples = 4096 draws).

Both outputs are local .parquet files; open-instruct loads them with ``--dataset_mixer_list <file> 1.0`` and split
``train`` (the only split it supports for local files).

    uv run python scripts/as_v2/make_splits.py \
        --dataset mnoukhov/deepscaler-10k-qwen3-4b-base-32samples-quartiles \
        --deepscaler-audit --out-dir "$AS_DATA/deepscaler_audited_v1" \
        --heldout-size 128 --min-rate 0.03 --max-rate 0.25
"""

import argparse
import filecmp
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Value, load_dataset

AUDIT = Path(__file__).with_name("deepscaler_audit_v1.json")
REFERENCE_FINDINGS = Path(__file__).with_name("deepscaler_reference_findings_v1.json")
# The reviewed 117 source rows, golds and reasons. Live worker outcomes never select the training cohort.
REFERENCE_FINDINGS_SHA256 = "316c05cbc7ae73acdc14ca7eaf128e8815937fa3a28e9260f695fdf96abdb835"


def select_heldout(
    ds: Dataset, size: int, min_rate: float, max_rate: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    for col in ("pass_count", "num_samples", "dataset", "messages"):
        if col not in ds.column_names:
            raise ValueError(f"missing column {col}; columns are {ds.column_names}")

    passes = np.asarray(ds["pass_count"], dtype=float)
    draws = np.asarray(ds["num_samples"], dtype=float)
    if not np.all(np.isfinite(passes) & np.isfinite(draws) & (draws > 0) & (passes >= 0) & (passes <= draws)):
        raise ValueError("expected finite prior counts with 0 <= pass_count <= num_samples and positive num_samples")
    rates = passes / draws
    # Match the messages rlvr_tokenize_v3 actually sends to the model, excluding a trailing assistant answer.
    prompt_keys = []
    for messages in ds["messages"]:
        prompt = messages[:-1] if len(messages) > 1 and messages[-1]["role"] == "assistant" else messages
        prompt_keys.append(tuple((msg["role"], msg["content"].strip()) for msg in prompt))
    counts = Counter(prompt_keys)
    unique = np.array([counts[key] == 1 for key in prompt_keys])
    eligible = np.flatnonzero(unique & (rates >= min_rate) & (rates <= max_rate))
    if eligible.size < size:
        raise ValueError(f"only {eligible.size} unique prompts have prior rate in [{min_rate}, {max_rate}]")
    rng = np.random.default_rng(seed)
    heldout = np.sort(rng.choice(eligible, size=size, replace=False))
    return heldout, rates


def audited_splits(ds: Dataset, heldout: set[int], audit: dict) -> tuple[Dataset, Dataset]:
    """Apply the sealed edits to original source rows only after selecting the evaluation questions."""
    changes = {change["before"]["problem"]: change for change in audit["changes"]}
    if len(changes) != len(audit["changes"]):
        raise ValueError("multiple audit entries for the same question")
    seen = set()
    source_digest = hashlib.sha256()
    heldout_ids = []
    train_rows, heldout_rows = [], []
    questions = Counter()
    rewritten = set()

    for index, row in enumerate(ds):
        messages = row["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError(f"expected the pinned single-user DeepScaleR question at row {index}")
        question = messages[0]["content"]
        payload = [question, row["ground_truth"], row["pass_count"], row["num_samples"]]
        source_digest.update((json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        row["source_row_index"] = index
        row["audit_change"] = "unchanged"
        change = changes.get(question)
        if change is not None:
            if question in seen or row["ground_truth"] != change["before"]["reference"]:
                raise ValueError(f"duplicate audit target or incorrect original gold at source row {index}")
            if index in heldout:
                raise ValueError(f"audited source row {index} falls in the frozen held-out set")
            seen.add(question)
            if change.get("exclude"):
                continue
            after = change["after"]
            if "problem" in after:
                question = after["problem"]
                row["messages"] = [{"role": "user", "content": question}]
                rewritten.add(" ".join(question.split()))
            if "reference" in after:
                reference = after["reference"]
                row["ground_truth"] = (
                    json.dumps(reference, separators=(",", ":"), sort_keys=True)
                    if isinstance(reference, dict)
                    else reference
                )
            row["audit_change"] = {
                frozenset({"problem"}): "prompt",
                frozenset({"reference"}): "reference",
                frozenset({"problem", "reference"}): "prompt_and_reference",
            }[frozenset(after)]
            # Vendor counts and generator metadata describe the original question/gold pair.
            for column in ds.column_names:
                if column in {"pass_count", "num_samples", "pass_rate"} or column.startswith(("generator_", "prior_")):
                    row[column] = None
        normalized = " ".join(question.split())
        questions[normalized] += 1
        if index in heldout:
            heldout_ids.append(hashlib.sha256(normalized.encode()).hexdigest())
            row["dataset"] = "math_deepscaler_heldout_hard"
            heldout_rows.append(row)
        else:
            row["dataset"] = "math_deepscaler"
            train_rows.append(row)

    if len(seen) != len(changes):
        raise ValueError(f"{len(changes) - len(seen)} expected original audit questions are absent")
    if source_digest.hexdigest() != audit["ordered_source_rows_sha256"]:
        raise ValueError("DeepScaleR source questions, golds, counts, or row order differ from the pinned release")
    if hashlib.sha256("\n".join(heldout_ids).encode()).hexdigest() != audit["heldout_prompt_ids_sha256"]:
        raise ValueError("held-out questions differ from the frozen DeepScaleR evaluation split")
    if any(questions[q] != 1 for q in rewritten):
        raise ValueError("an audited question would duplicate another retained question")
    features = Features({**ds.features, "source_row_index": Value("int64"), "audit_change": Value("string")})
    return Dataset.from_list(train_rows, features=features), Dataset.from_list(heldout_rows, features=features)


def exclude_failed_references(train: Dataset, heldout: Dataset, report: dict) -> Dataset:
    """Reproduce the approved exclusions using their exact source rows, independent of worker timing."""
    counts = report["counts"]
    findings = {r["source_row_index"]: r for r in report["findings"]}
    if (
        len(findings) != len(report["findings"])
        or len(train) != sum(counts["train_pending_priors"].values())
        or counts["heldout_hard"] != {"correct": len(heldout)}
    ):
        raise ValueError("frozen reference report does not describe these split sizes")
    keep = []
    for index, row in enumerate(train):
        finding = findings.pop(row["source_row_index"], None)
        if finding is None:
            keep.append(index)
            continue
        question = row["messages"][0]["content"]
        if (
            finding["split"] != "train_pending_priors"
            or finding["gold"] != row["ground_truth"]
            or finding["question_sha256"] != hashlib.sha256(question.encode()).hexdigest()
        ):
            raise ValueError(f"incorrect reference exclusion preimage at source row {row['source_row_index']}")
    if findings or len(keep) != counts["train_pending_priors"]["correct"]:
        raise ValueError("reference exclusions differ from the frozen training cohort")
    return train.select(keep)


def write_parquet(ds: Dataset, path: Path) -> None:
    # Preserve the mtime of identical releases: completed prior shards retain their dataset fingerprint.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        ds.to_parquet(str(staging))
        if path.exists() and filecmp.cmp(staging, path, shallow=False):
            return
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="HF dataset or local .parquet with pass_count / num_samples")
    p.add_argument("--split", default="train")
    p.add_argument("--revision", default=None, help="Hugging Face dataset revision")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--heldout-size", type=int, default=128)
    p.add_argument("--min-rate", type=float, default=0.03, help="Held-out prompts have prior rate >= this")
    p.add_argument("--max-rate", type=float, default=0.25, help="... and <= this")
    p.add_argument(
        "--heldout-dataset-name",
        default="math_heldout_hard",
        help="`dataset` column value (selects the math verifier and names the eval metrics)",
    )
    p.add_argument(
        "--deepscaler-audit",
        action="store_true",
        help="Apply the pinned prompt/gold audit and invalidate edited priors",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    audit = json.loads(AUDIT.read_bytes()) if args.deepscaler_audit else None
    if audit is not None and not args.dataset.endswith(".parquet"):
        if args.dataset != audit["source_dataset"] or args.revision not in {None, audit["source_revision"]}:
            raise ValueError("--deepscaler-audit requires the pinned DeepScaleR source and revision")
        args.revision = audit["source_revision"]

    if args.dataset.endswith(".parquet"):
        ds = load_dataset("parquet", data_files=args.dataset, split="train")
    else:
        ds = load_dataset(args.dataset, split=args.split, revision=args.revision)
    heldout, rates = select_heldout(ds, args.heldout_size, args.min_rate, args.max_rate, args.seed)
    heldout_set = set(heldout.tolist())
    train = [i for i in range(len(ds)) if i not in heldout_set]

    os.makedirs(args.out_dir, exist_ok=True)
    if audit is None:
        train_ds = ds.select(train)
        heldout_ds = ds.select(heldout.tolist())
        heldout_ds = heldout_ds.remove_columns("dataset").add_column(
            "dataset", [args.heldout_dataset_name] * len(heldout)
        )
        train_filename = "train.parquet"
    else:
        train_ds, heldout_ds = audited_splits(ds, heldout_set, audit)
        findings = REFERENCE_FINDINGS.read_bytes()
        if hashlib.sha256(findings).hexdigest() != REFERENCE_FINDINGS_SHA256:
            raise ValueError("reference findings differ from the reviewed exclusion manifest")
        report = json.loads(findings)
        if report["audit_sha256"] != hashlib.sha256(AUDIT.read_bytes()).hexdigest():
            raise ValueError("frozen reference findings belong to a different prompt audit")
        train_ds = exclude_failed_references(train_ds, heldout_ds, report)
        train_filename = "train_pending_priors.parquet"
    train_path = Path(args.out_dir) / train_filename
    heldout_path = Path(args.out_dir) / "heldout_hard.parquet"
    write_parquet(train_ds, train_path)
    write_parquet(heldout_ds, heldout_path)

    def describe(r: np.ndarray) -> str:
        return f"mean rate {r.mean():.3f}, {np.mean(r == 0):.1%} at 0, {np.mean(r <= 0.1):.1%} <= 0.1"

    known_rates = np.array(
        [c / n for c, n in zip(train_ds["pass_count"], train_ds["num_samples"]) if c is not None and n]
    )
    print(f"train   {train_path}: {len(train_ds)} rows, {len(train_ds) - len(known_rates)} pending priors")
    if len(known_rates):
        print(f"known training priors: {describe(known_rates)}")
    print(f"heldout {heldout_path}: {len(heldout_ds)} rows, {describe(rates[heldout])}")


if __name__ == "__main__":
    main()
