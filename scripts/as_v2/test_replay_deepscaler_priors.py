import json
import sqlite3
from types import SimpleNamespace

import pyarrow as pa
import pytest
from pyarrow import parquet as pq
from scripts.as_v2 import replay_deepscaler_priors as replay

from open_instruct.deepscaler_grader import Grade


def test_rewritten_prompt_uses_no_archived_draws(monkeypatch):
    reference = {"kind": "clock_time", "answer": "10:34"}
    calls = []

    def grader(answer, label):
        calls.append((answer, label))
        return Grade("correct", "clock")

    monkeypatch.setattr(replay, "grade_response", grader)
    record = replay.replay_row((3, "train_pending_priors", 9, json.dumps(reference), "prompt_and_reference", 8, []))
    assert record["status"] == "needs_generation"
    assert "draw_statuses" not in record
    assert calls == [(r"\boxed{10:34}", reference)]


def test_partial_replay_publishes_only_resolved_scores_and_preserves_mtime(tmp_path, monkeypatch):
    def grader(answer, label):
        assert label == "revised"
        status = "correct" if answer == r"\boxed{revised}" else answer
        return Grade(status, "parse_failure" if status == "unresolved" else "graded")

    monkeypatch.setattr(replay, "grade_response", grader)
    split = "train_pending_priors"
    old_draws = ["correct"] * 8 + ["missing_final"] * 20 + ["unresolved"] * 4
    record = replay.replay_row((0, split, 0, "revised", "reference", 0, old_draws))
    assert (record["pass_count"], record["num_samples"]) == (8, 28)
    args = SimpleNamespace(out_dir=tmp_path / "release", work_dir=tmp_path)
    raw = [{k: "generator" for k in replay.GENERATOR_COLUMNS}]
    tables = {split: pa.Table.from_pylist([{"source_row_index": 0}])}
    with sqlite3.connect(":memory:") as db:
        db.execute("create table grades(raw_idx int, data text)")
        db.execute("insert into grades values(0,?)", (json.dumps(record),))
        with pytest.raises(ValueError, match="Incomplete replay"):
            replay.publish(args, db, tables, raw, {0: (split, 0, "stale", "reference")})
        target = {0: (split, 0, "revised", "reference")}
        replay.publish(args, db, tables, raw, target)
        paths = list(args.out_dir.iterdir())
        mtimes = {p: p.stat().st_mtime_ns for p in paths}
        replay.publish(args, db, tables, raw, target)
        assert {p: p.stat().st_mtime_ns for p in paths} == mtimes
        row = pq.read_table(args.out_dir / f"{split}.parquet").to_pylist()[0]
        assert (row["pass_count"], row["num_samples"], row["pass_rate"]) == (8, 28, "8/28")
        assert (row["prior_draws"], row["prior_unresolved"], row["prior_original_pass_count"]) == (32, 4, 0)
        summary = json.loads((args.out_dir / "replay_summary.json").read_bytes())
        for name, digest in summary["files_sha256"].items():
            assert replay.file_sha(args.out_dir / name) == digest
        failed = replay.replay_row((0, split, 0, "revised", "reference", 0, ["unresolved"] * 32))
        db.execute("update grades set data=?", (json.dumps(failed),))
        with pytest.raises(ValueError, match="1 retained rows failed"):
            replay.publish(args, db, tables, raw, target)
        assert (
            json.loads((tmp_path / "replay_failures.json").read_bytes())[0]["status"] == "unusable_reference_or_draws"
        )
