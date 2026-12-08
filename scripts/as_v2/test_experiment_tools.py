import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset, load_dataset
from scripts.as_v2 import compare_runs, estimate_prior, make_splits, prepare_aime

REPO = Path(__file__).resolve().parents[2]
METRIC = "eval/math_heldout_hard/pass_at_1"


def test_split_excludes_duplicates_with_different_answers(tmp_path, monkeypatch):
    def row(question, answer, passes):
        return {
            "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
            "pass_count": passes,
            "num_samples": 10,
            "dataset": "math",
        }

    rows = [row("duplicate", "a", 1), row("duplicate", "b", 10), row("hard", "1", 1), row("easy", "2", 10)]
    source = tmp_path / "source.parquet"
    Dataset.from_list(rows).to_parquet(str(source))
    monkeypatch.setattr(
        sys, "argv", ["split", "--dataset", str(source), "--out-dir", str(tmp_path), "--heldout-size", "1"]
    )
    make_splits.main()
    held = load_dataset("parquet", data_files=str(tmp_path / "heldout_hard.parquet"), split="train")
    assert held[0]["messages"][0]["content"] == "hard"
    assert held[0]["dataset"] == "math_heldout_hard"
    train = load_dataset("parquet", data_files=str(tmp_path / "train.parquet"), split="train")
    assert [r["messages"][0]["content"] for r in train] == ["duplicate", "duplicate", "easy"]


def test_policy_cost_is_at_dispatch_and_limited_to_eval_coverage(tmp_path, monkeypatch):
    data = []
    for name, last_version in [("run1", 4), ("run2", 3)]:
        for step in range(1, 7):
            row = {"run": name, "_step": step, "compute/cost": 100 * step}
            if step == 3:
                row.update(
                    {METRIC: 0.1, "eval/model_step_min": 1, "eval/model_step_mean": 1, "eval/model_step_max": 1}
                )
            if step == 6:
                row.update(
                    {
                        METRIC: 0.5,
                        "eval/model_step_min": last_version - 1,
                        "eval/model_step_mean": last_version - 0.5,
                        "eval/model_step_max": last_version,
                    }
                )
            data.append(row)
    for row in data:
        if METRIC in row:
            row[METRIC + "_eligible_prompts"] = 128 if row["_step"] == 3 else 126
    frame = pd.DataFrame(data)
    for row in data:
        directory = tmp_path / row["run"] / "metrics"
        directory.mkdir(parents=True, exist_ok=True)
        step = row["_step"]
        (directory / f"train-{step}.json").write_text(json.dumps({"_step": step, "compute/cost": row["compute/cost"]}))
        if METRIC in row:
            evaluation = {key: value for key, value in row.items() if key == "_step" or key.startswith("eval/")}
            (directory / f"eval-{step}.json").write_text(json.dumps(evaluation))
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", "--local-runs-dir", str(tmp_path), "--runs", "run1", "run2", "--out-dir", str(tmp_path)],
    )
    compare_runs.main()
    out = pd.read_csv(tmp_path / "history.csv")
    assert METRIC + "_eligible_prompts" in out
    row = out[(out.run == "run2") & (out._step == 6)].iloc[0]
    assert tuple(row[["eval/cost_min", "eval/cost_mean", "eval/cost_max"]]) == (200, 250, 300)
    summary = (tmp_path / "summary.md").read_text()
    assert "run1 | 250 | 0.1400 | 0.3400" in summary
    assert "run2 | 250 | 0.1667 | 0.5000" in summary
    assert "126–128" in summary
    assert "multiple dispatch versions: 2" in summary
    with pytest.raises(ValueError, match="no shared compute range"):
        compare_runs.shared_budgets(
            {"a": pd.DataFrame({"eval/cost_mean": [1]}), "b": pd.DataFrame({"eval/cost_mean": [2]})}
        )
    assert compare_runs.shared_budgets({"r": pd.DataFrame({"eval/cost_mean": [2, 3]})}) == (None, 3)
    frame.loc[frame["_step"] == 1, "compute/cost"] = np.nan
    with pytest.raises(ValueError, match="missing training compute"):
        compare_runs.add_policy_costs(frame, [METRIC])


@pytest.mark.parametrize("arm", ["grpo", "ngu", "asv2", "asv2_full"])
def test_deepscaler_launcher_reaches_trainer_with_intended_settings(tmp_path, arm):
    # Capture the actual normal-entry-point argv and resume environment without starting any GPU job.
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\nprintf "%s\\n" "$WANDB_RUN_ID" "$WANDB_RESUME" "$RAY_ADDRESS" "$@"\n')
    uv.chmod(0o755)
    env = dict(
        os.environ,
        AS_ROOT=str(tmp_path),
        AS_REPO=str(REPO),
        AS_TAG="test",
        AS_STEPS="400",
        SEED="1",
        PATH=f"{tmp_path}:{os.environ['PATH']}",
    )
    output = subprocess.check_output(
        ["bash", str(REPO / "experiments/as_v2/deepscaler.sbatch"), arm], env=env, text=True
    )
    args = output.splitlines()
    assert args[1:4] == [f"ds_{arm}_s1_audit1_test", "allow", "local"]
    assert args[args.index("--total_episodes") + 1] == "51200"
    assert args[args.index("--num_learners_per_node") + 1] == args[args.index("--vllm_num_engines") + 1] == "2"
    assert ("--as_v2" in args) == arm.startswith("asv2")
    if arm in ("grpo", "ngu"):
        assert float(args[args.index("--never_give_up") + 1]) == (0.875 if arm == "ngu" else 0.0)
    assert args[args.index("--local_metrics_dir") + 1] == str(
        tmp_path / "runs" / f"ds_{arm}_s1_audit1_test" / "metrics"
    )
    assert ("--as_adapt_tau" in args) == (arm == "asv2_full")
    assert args[args.index("--eval_pass_at_k") + 1] == "32"


def test_prior_skip_preserves_vendor_and_rejects_stale_manifest(tmp_path, monkeypatch):
    dataset = Dataset.from_list(
        [{"ground_truth": "10", "pass_count": 4, "num_samples": 8, "prior_generator_model": "vendor"}]
    )
    source = tmp_path / "vendor.parquet"
    dataset.to_parquet(str(source))
    out = tmp_path / "output.parquet"
    argv = [
        "prior",
        "--dataset",
        str(source),
        "--model",
        "other",
        "--only-missing",
        "--output-parquet",
        str(out),
        "--work-dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    estimate_prior.main()
    result = load_dataset("parquet", data_files=str(out), split="train")[0]
    assert (result["prior_generator_model"], result["pass_count"], result["num_samples"]) == ("vendor", 4, 8)
    assert result["prior_temperature"] is None
    estimate_prior.main()
    manifest = json.loads((tmp_path / "args.json").read_text())
    assert manifest["num_samples"] == 128
    monkeypatch.setattr(sys, "argv", [*argv, "--num-samples", "1"])
    with pytest.raises(ValueError, match="another dataset or sampling configuration"):
        estimate_prior.main()


def test_prior_reuses_completed_shard_only_for_matching_input(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    Dataset.from_list([{"ground_truth": "1"}, {"ground_truth": "2"}]).to_parquet(str(source))
    output = tmp_path / "result.parquet"
    argv = [
        "prior",
        "--dataset",
        str(source),
        "--model",
        "stub",
        "--num-samples",
        "4",
        "--work-dir",
        str(tmp_path),
        "--output-parquet",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    ds = estimate_prior.load_rows(str(source), "train", None)
    estimate_prior.check_shard_manifest(estimate_prior.parse_args(), ds)
    shard = tmp_path / "shard_00000.jsonl"
    shard.write_text('{"row":0,"pass_count":0}\n{"row":1,"pass_count":4}\n')
    estimate_prior.main()
    result = load_dataset("parquet", data_files=str(output), split="train")
    assert list(result["pass_rate"]) == ["0/4", "4/4"]
    monkeypatch.setattr(sys, "argv", [*argv, "--num-samples", "8"])
    with pytest.raises(ValueError, match="another dataset"):
        estimate_prior.main()
    monkeypatch.setattr(sys, "argv", argv)
    shard.write_text('{"row":0,"pass_count":0}\n{"row":1,"pass_count":5}\n')
    with pytest.raises(ValueError, match="unexpected prior count"):
        estimate_prior.main()


def test_audited_prior_resume_keeps_unresolved_draws_out_of_denominator(tmp_path, monkeypatch):
    source = tmp_path / "replayed.parquet"
    row = {
        "source_row_index": 152,
        "dataset": "math_deepscaler",
        "ground_truth": "5",
        "pass_count": None,
        "num_samples": None,
        "prior_replay_status": "needs_generation",
    }
    Dataset.from_list([row]).to_parquet(str(source))
    out = tmp_path / "final.parquet"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prior",
            "--dataset",
            str(source),
            "--model",
            "model",
            "--only-missing",
            "--num-samples",
            "4",
            "--output-parquet",
            str(out),
            "--work-dir",
            str(tmp_path),
        ],
    )
    args = estimate_prior.parse_args()
    estimate_prior.check_shard_manifest(args, estimate_prior.load_rows(str(source), "train", None))
    (tmp_path / "shard_00000.jsonl").write_text('{"row":0,"pass_count":1,"num_samples":2}\n')
    estimate_prior.main()
    result = load_dataset("parquet", data_files=str(out), split="train")[0]
    assert (result["pass_count"], result["num_samples"], result["prior_unresolved"]) == (1, 2, 2)
    assert result["prior_replay_status"] == "freshly_graded"
    assert result["prior_source"] == "fresh_generation"
    assert result["prior_grader"] == estimate_prior.GRADER_VERSION

    source.touch()
    estimate_prior.main()
    (tmp_path / "shard_00000.jsonl").write_text('{"row":0,"pass_count":0,"num_samples":0}\n')
    with pytest.raises(ValueError, match="No resolved fresh draws for audited source row 152"):
        estimate_prior.main()

    with pytest.raises(ValueError, match="missing resolved draw count"):
        (tmp_path / "shard_00000.jsonl").write_text('{"row":0,"pass_count":1}\n')
        estimate_prior.main()


@pytest.mark.parametrize("use_public", [False, True])
def test_aime_routes_both_sources_to_math_verifier_and_rejects_duplicates(monkeypatch, use_public):
    problems = [f"Question {i}" for i in range(30)]

    def load(name, **kwargs):
        if use_public and name == prepare_aime.ORIGINAL:
            raise prepare_aime.DatasetNotFoundError("unavailable")
        if use_public:
            assert kwargs["revision"] == prepare_aime.PUBLIC_REVISION
            return [{"problem": text, "answer": i} for i, text in enumerate(problems)]
        return [
            {"messages": [{"role": "user", "content": text}], "ground_truth": str(i)}
            for i, text in enumerate(problems)
        ]

    monkeypatch.setattr(prepare_aime, "load_dataset", load)
    dataset, source = prepare_aime.prepare()
    assert len(dataset) == 30 and dataset[-1]["ground_truth"] == "29" and set(dataset["dataset"]) == {"math_aime_2025"}
    assert source.startswith(prepare_aime.PUBLIC if use_public else prepare_aime.ORIGINAL)
    problems[-1] = problems[0]
    with pytest.raises(ValueError, match="30 distinct"):
        prepare_aime.prepare()
