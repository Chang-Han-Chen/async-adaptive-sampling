import hashlib
import json
import sys

import pytest
from datasets import Dataset
from pyarrow import parquet
from scripts.as_v2 import make_splits


@pytest.fixture
def frozen():
    def row(question, gold, passes=10):
        return {
            "messages": [{"role": "user", "content": question}],
            "ground_truth": gold,
            "pass_count": passes,
            "num_samples": 10,
            "pass_rate": f"{passes}/10",
            "dataset": "math_deepscaler_quartile0",
            "generator_model": "vendor",
        }

    rows = [
        row("bad wording", "a"),
        row("bad gold", "b"),
        row("missing diagram", "c"),
        row("hard", "d", 1),
        row("duplicate", "e", 1),
        row("duplicate", "f", 1),
        row("both bad", "g"),
        row("gold unsupported", "85%"),
    ]
    source = "".join(
        json.dumps([r["messages"][0]["content"], r["ground_truth"], r["pass_count"], 10], separators=(",", ":")) + "\n"
        for r in rows
    )
    heldout_id = hashlib.sha256(b"hard").hexdigest()
    audit = {
        "changes": [
            {"before": {"problem": "bad wording", "reference": "a"}, "after": {"problem": "clear"}},
            {"before": {"problem": "bad gold", "reference": "b"}, "after": {"reference": "correct"}},
            {
                "before": {"problem": "both bad", "reference": "g"},
                "after": {"problem": "new", "reference": {"answer": "10:34", "kind": "clock_time"}},
            },
            {"before": {"problem": "missing diagram", "reference": "c"}, "exclude": True},
        ],
        "ordered_source_rows_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "heldout_prompt_ids_sha256": hashlib.sha256(heldout_id.encode()).hexdigest(),
    }
    return rows, audit


def test_audit_freezes_split_and_only_invalidates_edited_rows(tmp_path, monkeypatch, frozen):
    rows, audit = frozen
    source = tmp_path / "source.parquet"
    Dataset.from_list(rows).to_parquet(str(source))
    audit_file = tmp_path / "audit.json"
    audit_file.write_text(json.dumps(audit))
    monkeypatch.setattr(make_splits, "AUDIT", audit_file)
    findings = {
        "audit_sha256": hashlib.sha256(audit_file.read_bytes()).hexdigest(),
        "counts": {"train_pending_priors": {"correct": 5, "invalid_reference": 1}, "heldout_hard": {"correct": 1}},
        "findings": [
            {
                "source_row_index": 7,
                "question_sha256": hashlib.sha256(b"gold unsupported").hexdigest(),
                "split": "train_pending_priors",
                "gold": "85%",
                "status": "invalid_reference",
                "reason": "unparseable_gold",
            }
        ],
    }
    manifest = tmp_path / "reference_findings.json"
    manifest.write_text(json.dumps(findings))
    monkeypatch.setattr(make_splits, "REFERENCE_FINDINGS", manifest)
    monkeypatch.setattr(make_splits, "REFERENCE_FINDINGS_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    # Deterministic setup applies the reviewed manifest even without a grading worker.
    monkeypatch.setenv("DEEPSCALER_GRADER_PYTHON", "/nonexistent/frozen-exclusions-need-no-worker")
    monkeypatch.setattr(
        sys,
        "argv",
        ["split", "--dataset", str(source), "--out-dir", str(tmp_path), "--heldout-size", "1", "--deepscaler-audit"],
    )
    make_splits.main()
    train_path = tmp_path / "train_pending_priors.parquet"
    held_path = tmp_path / "heldout_hard.parquet"
    assert not (tmp_path / "train.parquet").exists()
    train = parquet.read_table(train_path).to_pylist()
    held = parquet.read_table(held_path).to_pylist()
    assert held == [
        dict(rows[3], dataset="math_deepscaler_heldout_hard", audit_change="unchanged", source_row_index=3)
    ]
    assert [r["source_row_index"] for r in train] == [0, 1, 4, 5, 6]
    assert [r["ground_truth"] for r in train] == ["a", "correct", "e", "f", '{"answer":"10:34","kind":"clock_time"}']
    assert [r["messages"][0]["content"] for r in train] == ["clear", "bad gold", "duplicate", "duplicate", "new"]
    assert [r["audit_change"] for r in train] == [
        "prompt",
        "reference",
        "unchanged",
        "unchanged",
        "prompt_and_reference",
    ]
    for row in train:
        index = row["source_row_index"]
        assert row["dataset"] == "math_deepscaler"
        if index in (4, 5):
            assert row == dict(
                rows[index], source_row_index=index, dataset="math_deepscaler", audit_change="unchanged"
            )
        else:
            assert all(row[col] is None for col in ["pass_count", "num_samples", "pass_rate", "generator_model"])
    times = (train_path.stat().st_mtime_ns, held_path.stat().st_mtime_ns)
    make_splits.main()
    assert (train_path.stat().st_mtime_ns, held_path.stat().st_mtime_ns) == times
    findings["findings"][0]["gold"] = "95%"
    manifest.write_text(json.dumps(findings))
    with pytest.raises(ValueError, match="differ from the reviewed exclusion manifest"):
        make_splits.main()
    monkeypatch.setattr(make_splits, "REFERENCE_FINDINGS_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="incorrect reference exclusion preimage"):
        make_splits.main()
    assert (train_path.stat().st_mtime_ns, held_path.stat().st_mtime_ns) == times


@pytest.mark.parametrize(
    ("mismatch", "error"),
    [
        ("old_gold", "incorrect original gold"),
        ("old_question", "audit questions are absent"),
        ("duplicate_target", "duplicate audit target"),
        ("heldout_edit", "falls in the frozen held-out"),
        ("new_collision", "would duplicate"),
        ("source_order", "row order"),
        ("other_heldout", "differ from the frozen"),
    ],
)
def test_invalid_audit_or_different_source_fails_closed(frozen, mismatch, error):
    rows, audit = frozen
    heldout = {3}
    if mismatch == "old_gold":
        rows[0]["ground_truth"] = "changed"
    elif mismatch == "old_question":
        rows[0]["messages"][0]["content"] += "!"
    elif mismatch == "duplicate_target":
        rows.append(rows[0])
    elif mismatch == "heldout_edit":
        heldout = {0}
    elif mismatch == "new_collision":
        audit["changes"][0]["after"]["problem"] = " hard  "
    elif mismatch == "source_order":
        rows[4], rows[5] = rows[5], rows[4]
    elif mismatch == "other_heldout":
        heldout = {5}
    with pytest.raises(ValueError, match=error):
        make_splits.audited_splits(Dataset.from_list(rows), heldout, audit)
