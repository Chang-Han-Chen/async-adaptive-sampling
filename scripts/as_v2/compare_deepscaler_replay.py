"""Audit individual old/new grading outcomes on a seeded sample of archived DeepScaleR responses.

Run in the training environment with the original MathVerifier dependencies. The published
archive supplies old per-prompt counts only, so rerun MathVerifier to get per-draw labels.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from pyarrow import parquet as pq
from scripts.as_v2.replay_deepscaler_priors import RESPONSES_REVISION, file_sha, get_sources

from open_instruct.deepscaler_grader import GRADER_VERSION
from open_instruct.ground_truth_utils import MathVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", required=True, type=Path)
    parser.add_argument("--responses-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sample-size", type=int, default=40, help="Unchanged prompts; include all reference-only edits"
    )
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    summary = json.loads((args.replay_dir / "replay_summary.json").read_bytes())
    evidence = args.replay_dir / "replay_evidence.jsonl"
    if (
        summary["responses_revision"] != RESPONSES_REVISION
        or summary["grader_version"] != GRADER_VERSION
        or summary["files_sha256"][evidence.name] != file_sha(evidence)
    ):
        raise ValueError("Replay evidence differs from the release manifest")
    with evidence.open() as f:
        rows = [r for line in f if (r := json.loads(line))["status"] == "replayed"]
    unchanged = sorted((r for r in rows if r["audit_change"] == "unchanged"), key=lambda r: r["source_row_index"])
    sampled = random.Random(args.seed).sample(unchanged, args.sample_size)
    sampled.extend(r for r in rows if r["audit_change"] == "reference")
    by_raw = {r["raw_row_index"]: r for r in sampled}
    verifier = MathVerifier()
    result, counts = [], defaultdict(Counter)
    start = 0
    for path in get_sources(args.responses_dir):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["completions", "ground_truth"]):
            for i in sorted(by_raw.keys() & range(start, start + len(batch))):
                row = by_raw[i]
                label = batch.column("ground_truth")[i - start].as_py()
                completions = batch.column("completions")[i - start].as_py()
                old = [int(verifier([], text, label).score > 0) for text in completions]
                for original, status in zip(old, row["draw_statuses"], strict=True):
                    before = "correct" if original else "wrong"
                    after = "wrong" if status == "missing_final" else status
                    counts[row["audit_change"]][f"{before}_to_{after}"] += 1
                result.append(
                    {
                        "source_row_index": row["source_row_index"],
                        "raw_row_index": i,
                        "audit_change": row["audit_change"],
                        "original_pass_count": row["original_pass_count"],
                        "legacy_scores": old,
                        "new_statuses": row["draw_statuses"],
                    }
                )
            start += len(batch)
    report = {
        "grader_version": GRADER_VERSION,
        "responses_revision": RESPONSES_REVISION,
        "seed": args.seed,
        "paired_draws": counts,
        "legacy_count_mismatches": [
            r["source_row_index"] for r in result if sum(r["legacy_scores"]) != r["original_pass_count"]
        ],
        "rows": result,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
