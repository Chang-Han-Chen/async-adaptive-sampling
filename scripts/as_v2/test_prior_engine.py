import json
import sys
from types import SimpleNamespace

import pytest
from datasets import Dataset
from scripts.as_v2 import estimate_prior

from open_instruct.deepscaler_grader import Grade
from open_instruct.qwen_math_template import QWEN_INSTRUCT_USER_BOXED_MATH


def test_single_engine_generates_missing_rows_and_resumes_journal(tmp_path, monkeypatch):
    source = tmp_path / "pending.parquet"
    output = tmp_path / "priors.parquet"
    work = tmp_path / "journal"
    rows = [
        dict(
            ground_truth="5",
            dataset="math_deepscaler",
            source_row_index=100 + i,
            messages=[{"role": "user", "content": f"row {i}"}],
            pass_count=2 if i == 0 else None,
            num_samples=3 if i == 0 else None,
            prior_replay_status="replayed" if i == 0 else "needs_generation",
        )
        for i in range(3)
    ]
    Dataset.from_list(rows).to_parquet(str(source))
    seen_seeds = []
    starts = []

    class FakeLLM:
        def __init__(self, **kwargs):
            assert kwargs["revision"] == kwargs["tokenizer_revision"] == "pinned"
            assert kwargs["tensor_parallel_size"] == 1 and kwargs["distributed_executor_backend"] == "uni"
            starts.append(kwargs["seed"])

        def generate(self, prompts, params, use_tqdm):
            assert use_tqdm is False
            assert len(prompts) == len(params) == 1
            parent = params[0]
            seen_seeds.append(parent.seed)
            assert (parent.n, parent.temperature, parent.top_p, parent.max_tokens) == (3, 1, 1, 8192)
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            index=i, text=["yes", "no", "unknown"][i], token_ids=[42] * (i + 1), finish_reason="stop"
                        )
                        for i in reversed(range(3))
                    ]
                )
            ]

    # The one-GPU path for audited DeepScaleR must also work in a vLLM-only environment.
    for module in ["ray", "open_instruct.ground_truth_utils", "open_instruct.dataset_transformation"]:
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(estimate_prior, "build_prompts", lambda ds, *args: [r["messages"][0]["content"] for r in ds])
    monkeypatch.setattr(
        estimate_prior,
        "grade_response",
        lambda text, label: Grade({"yes": "correct", "no": "wrong", "unknown": "unresolved"}[text], "fixture"),
    )
    argv = [
        "prior",
        "--dataset",
        str(source),
        "--only-missing",
        "--num-samples",
        "3",
        "--shard-size",
        "1",
        "--model",
        "model",
        "--model-revision",
        "pinned",
        "--seed",
        "7",
        "--save-completions",
        "--work-dir",
        str(work),
        "--output-parquet",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    estimate_prior.main()
    assert starts == [7]
    assert seen_seeds == [10, 13]
    ds = Dataset.from_parquet(str(output))
    assert ds["pass_count"] == [2, 1, 1] and ds["num_samples"] == [3, 2, 2]
    assert ds["prior_unresolved"] == [None, 1, 1]
    assert ds["prior_replay_status"] == ["replayed", "freshly_graded", "freshly_graded"]
    shard = work / "shard_00001.jsonl"
    record = json.loads(shard.read_text())
    assert (record["source_row_index"], record["row"], record["mean_response_tokens"]) == (102, 2, 2)
    assert [(d["draw_index"], d["seed"], d["score"], d["text"]) for d in record["completions"]] == [
        (0, 13, 1, "yes"),
        (1, 14, 0, "no"),
        (2, 15, None, "unknown"),
    ]
    estimate_prior.main()
    assert starts == [7]
    record["completions"][2]["seed"] = 0
    shard.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid saved completion journal"):
        estimate_prior.main()


def test_boxed_math_template_without_training_stack(monkeypatch):
    from transformers import AutoTokenizer  # noqa: PLC0415
    from transformers.utils.chat_template_utils import _compile_jinja_template  # noqa: PLC0415

    class TestTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert self.chat_template == QWEN_INSTRUCT_USER_BOXED_MATH
            assert not tokenize and add_generation_prompt
            return _compile_jinja_template(self.chat_template).render(messages=messages, add_generation_prompt=True)

    monkeypatch.setitem(sys.modules, "open_instruct.dataset_transformation", None)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model, revision: TestTokenizer())
    rows = Dataset.from_list(
        [{"messages": [{"role": "user", "content": "Two plus two?"}, {"role": "assistant", "content": "spoiler"}]}]
    )
    assert estimate_prior.build_prompts(rows, "Qwen/Qwen3-4B-Base", "qwen_instruct_user_boxed_math", "revision") == [
        "<|im_start|>user\nTwo plus two?\n\nPlease reason step by step, and put your final answer within \\boxed{}<|im_end|>\n<|im_start|>assistant\n"
    ]
