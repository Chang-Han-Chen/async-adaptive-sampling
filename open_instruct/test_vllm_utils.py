import asyncio
import dataclasses
import itertools
import logging
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import numpy as np
import vllm
from parameterized import parameterized
from vllm import logprobs as vllm_logprobs

from open_instruct import vllm_utils
from open_instruct.data_types import PromptRequest
from open_instruct.utils import ModelDims


class TestRolloutSeeds(unittest.TestCase):
    def dispatched_seeds(self, prompt_id, seed=1, is_eval=False):
        request = PromptRequest(
            prompt=[5],
            generation_config=vllm_utils.SamplingConfig(n=16, seed=seed),
            index=int(prompt_id.split("_")[1]),
            prompt_id=prompt_id,
            is_eval=is_eval,
        )
        actor = mock.Mock(request_metadata={}, active_tasks={})
        with (
            mock.patch.object(vllm_utils, "process_request", new_callable=mock.Mock) as process,
            mock.patch.object(vllm_utils.asyncio, "run_coroutine_threadsafe"),
        ):
            vllm_utils.add_request(actor, request)
        return [call.args[2].seed for call in process.call_args_list]

    def test_training_streams_change_by_run_prompt_epoch_visit_and_rollout(self):
        fresh = self.dispatched_seeds("0_42")
        retry = self.dispatched_seeds("0_42_1")
        other_streams = [
            *fresh,
            *retry,
            *self.dispatched_seeds("0_43"),
            *self.dispatched_seeds("1_42"),
            *self.dispatched_seeds("0_42", 2**63 - 1),
        ]
        self.assertEqual(len(set(other_streams)), 5 * 16)
        self.assertTrue(all(0 <= seed < 2**63 for seed in other_streams))
        self.assertEqual(retry, self.dispatched_seeds("0_42_1"))
        # This replay value also detects interpreter-dependent hash randomization or a change of seed scheme.
        self.assertEqual(fresh[0], 9168464155745202170)

    def test_evaluation_and_unseeded_requests_keep_their_streams(self):
        for prompt_id in ("0_42", "1_42"):
            self.assertEqual(self.dispatched_seeds(prompt_id, 7, is_eval=True), list(range(7, 23)))
        for is_eval in (True, False):
            self.assertEqual(self.dispatched_seeds("0_42", None, is_eval), [None] * 16)


class TestTruncateEnvOutputTokens(unittest.TestCase):
    @parameterized.expand(
        [
            ("no_truncation", [1, 2, 3, 4, 5], 10, 5, 100, 50, [1, 2, 3, 4, 5], 0),
            ("truncate_max_model_len", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95, 5, 100, 50, [1, 2, 3, 4, 5], 5),
            ("truncate_max_tokens", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 10, 47, 100, 50, [1, 2, 3], 0),
            ("truncate_both_limits", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95, 47, 100, 50, [1, 2, 3], 5),
            ("no_space_for_model", [1, 2, 3], 100, 5, 100, 50, [], 3),
            ("no_remaining_response", [1, 2, 3], 10, 50, 100, 50, [], 0),
            ("empty_input", [], 10, 5, 100, 50, [], 0),
        ]
    )
    def test_truncate_tool_output_tokens(
        self, name, tokens, prompt_len, response_len, max_model_len, max_tokens, expected_tokens, expected_excess
    ):
        result, excess = vllm_utils.truncate_tool_output_tokens(
            tokens, prompt_len, response_len, max_model_len, max_tokens
        )
        self.assertEqual(result, expected_tokens)
        self.assertEqual(excess, expected_excess)


class TestVllmUtils3(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)

    def tearDown(self):
        logging.disable(logging.NOTSET)

    def test_process_outputs_with_tools(self):
        """Test that process_completed_request correctly handles outputs with tool attributes.

        Tests the new process_completed_request function which combined process_output and _process_completed_request.
        """

        def create_mock_logprobs(token_ids):
            return [-0.1 * tid for tid in token_ids]

        idx = 43039
        epoch = 0
        prompt_id = f"{epoch}_{idx}"

        mock_request = PromptRequest(
            prompt=[1, 2, 3], generation_config=None, is_eval=False, index=idx, prompt_id=prompt_id
        )
        request_id = vllm_utils.make_request_id(mock_request)

        mock_output1 = MagicMock(spec=vllm.CompletionOutput)
        mock_output1.token_ids = [1, 2, 3]
        mock_output1.logprobs = create_mock_logprobs([1, 2, 3])
        mock_output1.mask = [1, 1, 1]
        mock_output1.rollout_state = {
            "step_count": 1,
            "timeout": False,
            "tool_error": "",
            "tool_output": "result1",
            "tool_runtime": 0.5,
            "tool_call_stats": [],
            "rewards": [],
            "done": False,
            "info": {},
        }
        mock_output1.finish_reason = "stop"

        mock_output2 = MagicMock(spec=vllm.CompletionOutput)
        mock_output2.token_ids = [4, 5, 6]
        mock_output2.logprobs = create_mock_logprobs([4, 5, 6])
        mock_output2.mask = [1, 1, 1]
        mock_output2.rollout_state = {
            "step_count": 2,
            "timeout": False,
            "tool_error": "",
            "tool_output": "result2",
            "tool_runtime": 0.3,
            "tool_call_stats": [],
            "rewards": [],
            "done": False,
            "info": {},
        }
        mock_output2.finish_reason = "stop"

        mock_request_output = MagicMock(spec=vllm.RequestOutput)
        mock_request_output.request_id = request_id
        mock_request_output.outputs = [mock_output1, mock_output2]
        mock_request_output.prompt = "test prompt"
        mock_request_output.prompt_token_ids = [1, 2, 3]
        mock_request_output.finished = True

        request_metadata = {
            request_id: {
                "is_eval": False,
                "index": idx,
                "prompt_id": prompt_id,
                "prompt_token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "start_time": 1000.0,
                "model_step": 0,
            }
        }

        result, is_eval, _example = vllm_utils.process_completed_request(
            request_id=request_id,
            outs=[mock_request_output],
            current_time=1001.0,
            use_tools=True,
            request_metadata=request_metadata,
        )

        # Verify is_eval is correct
        self.assertFalse(is_eval)

        # Verify that we get both responses
        self.assertEqual(len(result.responses), 2, "Expected exactly 2 responses")

        # Verify the responses are correct
        self.assertEqual(result.responses[0], [1, 2, 3])
        self.assertEqual(result.responses[1], [4, 5, 6])

        # Verify masks are correct
        self.assertEqual(len(result.masks), 2)
        self.assertEqual(result.masks[0], [1, 1, 1])
        self.assertEqual(result.masks[1], [1, 1, 1])

        # Verify request_info has correct tool attributes (read from rollout_state dicts)
        self.assertEqual(result.request_info.num_calls, [1, 2])
        self.assertEqual(result.request_info.tool_outputs, ["result1", "result2"])
        self.assertEqual(result.request_info.tool_runtimes, [0.5, 0.3])
        self.assertEqual(result.request_info.tool_calleds, [True, True])

    def test_process_outputs_without_tools(self):
        """Test that process_completed_request correctly handles outputs without tool attributes."""

        def create_mock_logprobs(token_ids):
            return [-0.1 * tid for tid in token_ids]

        idx = 200
        epoch = 0
        prompt_id = f"{epoch}_{idx}"

        mock_request = PromptRequest(
            prompt=[1, 2, 3], generation_config=None, is_eval=True, index=idx, prompt_id=prompt_id
        )
        request_id = vllm_utils.make_request_id(mock_request)

        mock_output1 = MagicMock(spec=vllm.CompletionOutput)
        mock_output1.token_ids = [1, 2, 3]
        mock_output1.logprobs = create_mock_logprobs([1, 2, 3])
        mock_output1.finish_reason = "stop"

        mock_output2 = MagicMock(spec=vllm.CompletionOutput)
        mock_output2.token_ids = [4, 5, 6]
        mock_output2.logprobs = create_mock_logprobs([4, 5, 6])
        mock_output2.finish_reason = "length"

        mock_request_output = MagicMock(spec=vllm.RequestOutput)
        mock_request_output.request_id = request_id
        mock_request_output.outputs = [mock_output1, mock_output2]
        mock_request_output.prompt = "test prompt"
        mock_request_output.prompt_token_ids = [1, 2, 3]
        mock_request_output.finished = True

        request_metadata = {
            request_id: {
                "is_eval": True,
                "index": idx,
                "prompt_id": prompt_id,
                "prompt_token_ids": [1, 2, 3, 4, 5],
                "start_time": 2000.0,
                "model_step": 0,
            }
        }

        result, is_eval, _example = vllm_utils.process_completed_request(
            request_id=request_id,
            outs=[mock_request_output],
            current_time=2000.5,
            use_tools=False,
            request_metadata=request_metadata,
        )

        # Verify is_eval is correct
        self.assertTrue(is_eval)

        # Verify that we get both responses
        self.assertEqual(len(result.responses), 2, "Expected exactly 2 responses")

        # Verify the responses are correct
        self.assertEqual(result.responses[0], [1, 2, 3])
        self.assertEqual(result.responses[1], [4, 5, 6])

        # Verify finish reasons
        self.assertEqual(result.finish_reasons[0], "stop")
        self.assertEqual(result.finish_reasons[1], "length")

        # Verify default masks (all 1s when no tools)
        self.assertEqual(result.masks[0], [1, 1, 1])
        self.assertEqual(result.masks[1], [1, 1, 1])

        # Verify request_info has default values when tools are not used
        self.assertEqual(result.request_info.num_calls, [0, 0])
        self.assertEqual(result.request_info.timeouts, [False, False])
        self.assertEqual(result.request_info.tool_errors, ["", ""])
        self.assertEqual(result.request_info.tool_outputs, ["", ""])
        self.assertEqual(result.request_info.tool_runtimes, [0.0, 0.0])
        self.assertEqual(result.request_info.tool_calleds, [False, False])
        self.assertEqual(result.request_info.rollout_states, [{}, {}])

    def test_process_completed_request_generation_time(self):
        idx = 201
        epoch = 0
        prompt_id = f"{epoch}_{idx}"

        mock_request = PromptRequest(
            prompt=[1, 2, 3], generation_config=None, is_eval=False, index=idx, prompt_id=prompt_id
        )
        request_id = vllm_utils.make_request_id(mock_request)

        mock_output = MagicMock(spec=vllm.CompletionOutput)
        mock_output.token_ids = [7, 8]
        mock_output.logprobs = [-0.7, -0.8]
        mock_output.finish_reason = "stop"

        mock_request_output = MagicMock(spec=vllm.RequestOutput)
        mock_request_output.request_id = f"{request_id}_0"
        mock_request_output.outputs = [mock_output]
        mock_request_output.prompt_token_ids = [1, 2, 3]

        request_metadata = {
            request_id: {
                "is_eval": False,
                "index": idx,
                "prompt_id": prompt_id,
                "prompt_token_ids": [1, 2, 3],
                "start_time": 100.0,
            }
        }

        result, is_eval, example = vllm_utils.process_completed_request(
            request_id=request_id,
            outs=[mock_request_output],
            current_time=101.5,
            use_tools=False,
            request_metadata=request_metadata,
        )

        self.assertFalse(is_eval)
        self.assertIsNone(example)
        self.assertEqual(result.responses, [[7, 8]])
        self.assertEqual(result.token_statistics.generation_time, 1.5)


class TestModelDimsFromVllmConfig(unittest.TestCase):
    def test_model_dims_from_vllm_config(self):
        expected_dims = ModelDims(
            num_layers=28,
            hidden_size=3584,
            intermediate_size=18944,
            vocab_size=152064,
            num_attn_heads=28,
            head_dim=128,
            num_kv_heads=4,
            device_name="h100",
        )

        mock_hf_text_config = mock.Mock()
        mock_hf_text_config.intermediate_size = 18944
        mock_hf_text_config.sliding_window = None
        mock_hf_text_config.num_attention_heads = 28
        mock_hf_text_config.num_key_value_heads = 4

        mock_model_config = mock.Mock()
        mock_model_config.get_hidden_size.return_value = 3584
        mock_model_config.get_num_layers.return_value = 28
        mock_model_config.get_vocab_size.return_value = 152064
        mock_model_config.get_head_size.return_value = 128
        mock_model_config.hf_text_config = mock_hf_text_config

        mock_vllm_config = mock.Mock()
        mock_vllm_config.model_config = mock_model_config
        mock_vllm_config.parallel_config = mock.Mock()

        with (
            mock.patch("torch.cuda.get_device_name", return_value="NVIDIA H100 80GB HBM3"),
            mock.patch("torch.cuda.is_available", return_value=True),
        ):
            vllm_dims = vllm_utils.model_dims_from_vllm_config(mock_vllm_config)

        self.assertEqual(vllm_dims, expected_dims)


class TestProcessRequest(unittest.IsolatedAsyncioTestCase):
    def make_actor(self):
        actor = mock.Mock()
        actor.server_port = 8000
        actor.model_name = "test-model"
        actor.tool_actor_map = {}
        actor.tool_actors = {}
        actor.tool_parser = mock.Mock()
        actor.tool_parser.get_tool_calls.return_value = []
        actor.pools = {}
        actor.mask_tool_use = False
        actor.per_turn_max_tokens = None
        actor.active_tasks = {}
        actor.completion_queue = mock.Mock()
        actor.request_metadata = {
            "base-request": {
                "prompt_token_ids": [11, 22],
                "active_tools": None,
                "original_sampling_params": vllm_utils.SamplingConfig(n=2),
            }
        }

        actor.llm_engine = mock.Mock()
        actor.llm_engine.model_config.max_model_len = 1024
        return actor

    def add_tool(self, actor):
        target = mock.Mock()
        pool = mock.Mock()
        pool.acquire.remote = mock.AsyncMock(return_value=target)
        target.reset.remote = mock.AsyncMock(return_value=(None, None))
        target.get_response_role.remote = mock.AsyncMock(return_value="tool")
        target.get_metrics.remote = mock.AsyncMock(return_value={})
        target.step.remote = mock.AsyncMock(
            return_value=SimpleNamespace(result="42", reward=1, done=False, metadata={})
        )
        actor.pools = {"calc": pool}
        actor.tool_call_timeout = 5
        actor.tool_parser.get_tool_calls.side_effect = lambda text: (
            [SimpleNamespace(name="calc", args={"n": 42})] if text == "call" else []
        )
        actor.tool_parser.format_tool_outputs.return_value = "42"
        actor.llm_engine.tokenizer.encode.return_value = [51, 52]
        actor.mask_tool_use = True
        return target, pool

    async def test_process_request_sends_top_k_via_extra_body(self):
        actor = self.make_actor()

        api_response = mock.Mock()
        api_response.choices = [
            mock.Mock(token_ids=[101, 102], logprobs=mock.Mock(token_logprobs=[-0.1, -0.2]), finish_reason="stop")
        ]
        actor.client.completions.create = mock.AsyncMock(return_value=api_response)

        sampling_params = vllm_utils.SamplingConfig(
            temperature=0.7, top_p=0.9, top_k=17, max_tokens=32, n=1, stop=["</s>"], seed=123, logprobs=1
        )

        with mock.patch("open_instruct.vllm_utils._check_health", new=mock.AsyncMock()):
            await vllm_utils.process_request(actor, "base-request_0", sampling_params)

        actor.client.completions.create.assert_awaited_once()
        create_kwargs = actor.client.completions.create.await_args_list[0].kwargs

        self.assertNotIn("top_k", create_kwargs)
        self.assertEqual(create_kwargs["extra_body"]["top_k"], 17)
        self.assertEqual(create_kwargs["extra_body"]["cache_salt"], "base-request")
        actor.llm_engine.generate.assert_not_called()

    async def test_two_turn_native_and_http_rollouts(self):
        # First turn samples one token inside the head and one outside. The tool inserts two tokens.
        turns = [
            ("call", "stop", [([101, 101, 104], [-0.25, -0.25, -1.5], 1), ([102, 104, 105], [-5, -0.5, -1], 10)]),
            ("answer", "length", [([103, 104, 103], [-1.25, -0.5, -1.25], 2)]),
        ]
        params = vllm_utils.SamplingConfig(
            temperature=0.7, top_p=0.85, top_k=17, max_tokens=7, min_tokens=1, stop=["END"], seed=987, logprobs=2
        )
        expected_prompts = [[11, 22], [11, 22, 101, 102, 51, 52]]
        results = []

        async def engine_response(output):
            yield SimpleNamespace(finished=True, outputs=[output])

        for native in (False, True):
            actor = self.make_actor()
            target, pool = self.add_tool(actor)
            actor.per_turn_max_tokens = 4
            responses = []
            for text, finish, rows in turns:
                flat = vllm_logprobs.FlatLogprobs()
                for ids, lps, rank in rows:
                    vllm_logprobs.append_logprobs_for_next_position(flat, ids, lps, itertools.repeat(None), rank, 2)
                output = SimpleNamespace(
                    index=0,
                    text=text,
                    finish_reason=finish,
                    token_ids=[ids[0] for ids, _, _ in rows],
                    logprobs=flat if native else SimpleNamespace(token_logprobs=[lps[0] for _, lps, _ in rows]),
                )
                responses.append(output)

            actor.llm_engine.generate.side_effect = [engine_response(output) for output in responses]
            actor.client.completions.create = mock.AsyncMock(
                side_effect=[SimpleNamespace(choices=[r]) for r in responses]
            )
            with mock.patch.object(vllm_utils, "_check_health", new_callable=mock.AsyncMock) as check_health:
                await vllm_utils.process_request(
                    actor, "base-request_0", dataclasses.replace(params, logprobs=2 if native else 1)
                )
            if native:
                check_health.assert_not_awaited()
                actor.client.completions.create.assert_not_awaited()
                self.assertEqual(actor.llm_engine.generate.call_count, 2)
                for i, call in enumerate(actor.llm_engine.generate.call_args_list):
                    prompt = call.kwargs["prompt"]
                    config = call.kwargs["sampling_params"]
                    self.assertEqual(
                        prompt,
                        {"type": "token", "prompt_token_ids": expected_prompts[i], "cache_salt": "base-request"},
                    )
                    self.assertEqual(call.kwargs["request_id"], f"base-request_0:turn:{i}")
                    for key in ("n", "temperature", "top_p", "top_k", "min_tokens", "stop", "seed", "logprobs"):
                        self.assertEqual(getattr(config, key), getattr(params, key))
                    self.assertEqual(config.max_tokens, [4, 3][i])
                    self.assertEqual(config.output_kind.name, "FINAL_ONLY")
                    self.assertTrue(config.flat_logprobs)
                    self.assertTrue(config.include_stop_str_in_output)
                    self.assertFalse(config.skip_special_tokens)
            else:
                actor.llm_engine.generate.assert_not_called()
                self.assertEqual(actor.client.completions.create.await_count, 2)

            target.step.remote.assert_awaited_once()
            pool.release.remote.assert_called_once_with(target)
            queued = actor.completion_queue.put.call_args.args[0]
            self.assertEqual((queued["expected_n"], queued["use_tools"]), (2, True))
            result = queued["request_output"].outputs[0]
            self.assertEqual(result.token_ids, [101, 102, 51, 52, 103])
            self.assertEqual(result.logprobs, [-0.25, -5, 0, 0, -1.25])
            self.assertEqual(result.mask, [1, 1, 0, 0, 1])
            self.assertEqual(result.cumulative_logprob, -6.5)
            self.assertEqual(result.finish_reason, "length")
            if native:
                np.testing.assert_array_equal(result.topk_ids, [[101, 104], [104, 105], [0, 0], [0, 0], [104, 103]])
                np.testing.assert_array_equal(
                    result.topk_logprobs, [[-0.25, -1.5], [-0.5, -1], [-np.inf] * 2, [-np.inf] * 2, [-0.5, -1.25]]
                )
            else:
                self.assertIsNone(result.topk_ids)
                self.assertIsNone(result.topk_logprobs)
            results.append(dataclasses.replace(result, topk_ids=None, topk_logprobs=None))
        self.assertEqual(results[0], results[1])

    async def test_cancel_native_generation_releases_tool_and_skips_completion(self):
        actor = self.make_actor()
        target, pool = self.add_tool(actor)
        started = asyncio.Event()
        closed = asyncio.Event()

        async def generate(prompt, sampling_params, request_id):
            self.assertEqual(sampling_params.top_k, 0)
            self.assertIsNone(sampling_params.seed)
            try:
                started.set()
                await asyncio.Event().wait()
                yield
            finally:
                closed.set()

        actor.llm_engine.generate = generate
        task = asyncio.create_task(
            vllm_utils.process_request(actor, "base-request_0", vllm_utils.SamplingConfig(logprobs=2))
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(closed.is_set())
        pool.release.remote.assert_called_once_with(target)
        actor.completion_queue.put.assert_not_called()

    async def test_incomplete_or_failed_native_generation_is_not_queued(self):
        async def stream(responses):
            for response in responses:
                yield response

        for finished, reason in [(False, "stop"), (True, "abort"), (True, "error")]:
            with self.subTest(finished=finished, reason=reason):
                actor = self.make_actor()
                target, pool = self.add_tool(actor)
                response = SimpleNamespace(finished=finished, outputs=[SimpleNamespace(finish_reason=reason)])
                actor.llm_engine.generate.return_value = stream([response])
                with self.assertRaisesRegex(RuntimeError, "base-request_0:turn:0"):
                    await vllm_utils.process_request(actor, "base-request_0", vllm_utils.SamplingConfig(logprobs=2))
                pool.release.remote.assert_called_once_with(target)
                actor.completion_queue.put.assert_not_called()


if __name__ == "__main__":
    unittest.main()
