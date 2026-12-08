"""Reproduce the DeepScaleR gold self-check with the same worker used for online rewards.

From the repository root, check the original source before applying the frozen reference exclusions:

    python -m scripts.as_v2.check_deepscaler_references --source-parquet <pinned-source.parquet> --output <report.json>

Each prompt's retained gold is placed in a final box. A successful self-check tests verifier support;
mathematical correctness of the source answer requires a separate audit.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from scripts.as_v2.make_splits import AUDIT, audited_splits, select_heldout

from open_instruct.deepscaler_grader import GRADER_VERSION, grade_response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = load_dataset("parquet", data_files=str(args.source_parquet), split="train")
    heldout_indices, _ = select_heldout(source, size=128, min_rate=0.03, max_rate=0.25, seed=0)
    train, heldout = audited_splits(source, set(heldout_indices.tolist()), json.loads(AUDIT.read_bytes()))
    counts = {}
    findings = []
    for name, split in (("heldout_hard", heldout), ("train_pending_priors", train)):
        statuses = Counter()
        for row in split:
            label = row["ground_truth"]
            answer = json.loads(label)["answer"] if label.startswith('{"') else label
            grade = grade_response(r"\boxed{" + answer + "}", label)
            statuses[grade.status] += 1
            if grade.status != "correct":
                question = row["messages"][0]["content"]
                findings.append(
                    {
                        "split": name,
                        "source_row_index": row["source_row_index"],
                        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                        "gold": label,
                        "status": grade.status,
                        "reason": grade.reason,
                    }
                )
        counts[name] = dict(sorted(statuses.items()))
    report = {
        "grader_version": GRADER_VERSION,
        "audit_sha256": hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
        "counts": counts,
        "findings": findings,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
