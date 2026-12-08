import json
import tempfile
import time
import unittest
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

from datasets import Dataset

from open_instruct import data_loader as data_loader_lib
from open_instruct import grpo_utils
from open_instruct.data_types import EnvConfig, GenerationResult, RequestInfo, TokenStatistics
from open_instruct.dataset_transformation import (
    GROUND_TRUTHS_KEY,
    INPUT_IDS_PROMPT_KEY,
    RAW_PROMPT_KEY,
    VERIFIER_SOURCE_KEY,
)
from open_instruct.grpo_fast import create_generation_configs, maybe_evaluate


class _QueueWithSize:
    def __init__(self, size: int):
        self._size = size

    def qsize(self) -> int:
        return self._size


class TestCreateGenerationConfigs(unittest.TestCase):
    def test_eval_response_length_defaults_to_response_length(self):
        streaming_config = data_loader_lib.StreamingDataLoaderConfig(
            max_prompt_token_length=128, response_length=128, pack_length=512
        )
        self.assertEqual(streaming_config.eval_response_length, streaming_config.response_length)

    def test_eval_uses_pass_at_k_and_eval_response_length(self):
        args = grpo_utils.GRPOExperimentConfig(eval_pass_at_k=8)
        streaming_config = data_loader_lib.StreamingDataLoaderConfig(response_length=256, eval_response_length=512)
        vllm_config = data_loader_lib.VLLMConfig()

        configs = create_generation_configs(args, streaming_config, vllm_config)

        self.assertEqual(configs["train"].n, streaming_config.num_samples_per_prompt_rollout)
        self.assertEqual(configs["train"].max_tokens, 256)
        self.assertEqual(configs["eval"].n, 8)
        self.assertEqual(configs["eval"].max_tokens, 512)

    def test_vllm_max_model_len_uses_longest_response_length(self):
        streaming_config = data_loader_lib.StreamingDataLoaderConfig(
            max_prompt_token_length=1024, response_length=256, eval_response_length=512, pack_length=1536
        )
        max_model_len = streaming_config.max_prompt_token_length + max(
            streaming_config.response_length, streaming_config.eval_response_length
        )
        self.assertEqual(max_model_len, 1536)


class TestMaybeEvaluate(unittest.TestCase):
    def _build_eval_dataset(self, num_prompts: int) -> Dataset:
        return Dataset.from_dict(
            {
                INPUT_IDS_PROMPT_KEY: [[1, 2, 3] for _ in range(num_prompts)],
                GROUND_TRUTHS_KEY: ["42" for _ in range(num_prompts)],
                VERIFIER_SOURCE_KEY: ["math_deepscaler_heldout_hard"] * num_prompts,
                RAW_PROMPT_KEY: ["prompt" for _ in range(num_prompts)],
                "index": list(range(num_prompts)),
            }
        )

    def test_non_final_step_defers_when_eval_results_incomplete(self):
        args = SimpleNamespace(num_training_steps=10, with_tracking=False)
        eval_dataset = self._build_eval_dataset(num_prompts=3)
        eval_queue = _QueueWithSize(size=2)
        eval_generation_config = SimpleNamespace(n=32)

        with patch("open_instruct.grpo_fast.accumulate_inference_batches") as mock_accumulate:
            maybe_evaluate(
                args=args,
                training_step=5,
                evaluation_inference_results_Q=eval_queue,
                tokenizer=Mock(),
                episode=0,
                eval_dataset=eval_dataset,
                eval_generation_config=eval_generation_config,
                model_dims=Mock(),
                base_env_config=EnvConfig(),
                max_possible_score=1.0,
            )

        mock_accumulate.assert_not_called()

    def test_final_step_calls_accumulate_even_when_queue_is_incomplete(self):
        args = SimpleNamespace(num_training_steps=10, with_tracking=False)
        eval_dataset = self._build_eval_dataset(num_prompts=3)
        eval_queue = _QueueWithSize(size=0)
        eval_generation_config = SimpleNamespace(n=32)

        with patch("open_instruct.grpo_fast.accumulate_inference_batches", side_effect=Empty) as mock_accumulate:
            maybe_evaluate(
                args=args,
                training_step=10,
                evaluation_inference_results_Q=eval_queue,
                tokenizer=Mock(),
                episode=0,
                eval_dataset=eval_dataset,
                eval_generation_config=eval_generation_config,
                model_dims=Mock(),
                base_env_config=EnvConfig(),
                max_possible_score=1.0,
            )

        mock_accumulate.assert_called_once()

    def _evaluate_scores(self, scores_by_prompt):
        results = Queue()
        n = len(scores_by_prompt[0])
        for index, scores in enumerate(scores_by_prompt):
            results.put(
                GenerationResult(
                    index=index,
                    prompt_id=f"0_{index}",
                    model_step=102 + 2 * index,
                    start_time=time.perf_counter(),
                    responses=[[1] for _ in scores],
                    finish_reasons=["stop"] * n,
                    masks=[[1] for _ in scores],
                    logprobs=[[0.0] for _ in scores],
                    reward_scores=scores,
                    reward_metrics={},
                    request_info=RequestInfo([0] * n, [0] * n, [""] * n, [""] * n, [0.0] * n, [False] * n),
                    token_statistics=TokenStatistics(num_prompt_tokens=3, num_response_tokens=n, generation_time=1.0),
                )
            )
        tokenizer = Mock(pad_token="<pad>")
        tokenizer.batch_decode.side_effect = lambda ids, **kwargs: ["response"] * len(ids)
        with (
            tempfile.TemporaryDirectory() as metrics_dir,
            patch("open_instruct.grpo_fast.print_rich_single_line_metrics"),
            patch("open_instruct.grpo_fast.print_rich_table"),
        ):
            self.assertTrue(
                maybe_evaluate(
                    args=SimpleNamespace(num_training_steps=200, with_tracking=False, local_metrics_dir=metrics_dir),
                    training_step=100,
                    evaluation_inference_results_Q=results,
                    tokenizer=tokenizer,
                    episode=0,
                    eval_dataset=self._build_eval_dataset(len(scores_by_prompt)),
                    eval_generation_config=SimpleNamespace(n=n),
                    model_dims=Mock(),
                    max_possible_score=1.0,
                )
            )
            return json.loads((Path(metrics_dir) / "eval-100.json").read_text())

    def test_records_eval_model_step_summary(self):
        logged = self._evaluate_scores([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(logged["eval/model_step_min"], 102.0)
        self.assertEqual(logged["eval/model_step_max"], 104.0)
        self.assertEqual(logged["eval/model_step_mean"], 103.0)

    def test_records_pass_at_k_metrics(self):
        logged = self._evaluate_scores([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(logged["eval/pass_at_1"], 0.5)
        self.assertEqual(logged["eval/pass_at_2"], 1.0)
        self.assertEqual(logged["eval/pass_at_1_unbiased"], 0.5)
        self.assertEqual(logged["eval/pass_at_2_unbiased"], 1.0)

    def test_unresolved_draws_keep_prompt_coverage_in_logged_pass_at_k(self):
        missing = float("nan")
        logged = self._evaluate_scores([[missing] * 4, [1.0, 0.0, missing, missing], [1.0, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(logged["eval/scores"], 2 / 6)
        for prefix in ("eval", "eval/math_deepscaler_heldout_hard"):
            self.assertEqual(logged[f"{prefix}/graded_draws"], 6)
            self.assertEqual(logged[f"{prefix}/unresolved_draws"], 6)
            for k, count, rate in ((1, 2, 0.375), (2, 2, 0.75), (4, 1, 1.0)):
                self.assertEqual(logged[f"{prefix}/pass_at_{k}_eligible_prompts"], count)
                self.assertEqual(logged[f"{prefix}/pass_at_{k}"], rate)


if __name__ == "__main__":
    unittest.main()
