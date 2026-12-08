"""Integration test of AS-v2 inside accumulate_inference_batches (CPU, no Ray cluster or vLLM needed)."""

import hashlib
import types
import unittest
from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from datasets import Dataset

from open_instruct import adaptive_v2, data_loader, data_types, score_centering
from open_instruct.dataset_transformation import (
    GROUND_TRUTHS_KEY,
    INPUT_IDS_PROMPT_KEY,
    RAW_PROMPT_KEY,
    VERIFIER_SOURCE_KEY,
)
from open_instruct.rl_utils import PackedSequences, pack_sequences

N = 8  # rollouts per visit
R = 10.0  # max_possible_score


class _ListQueue:
    def __init__(self, items=None):
        self.items = list(items or [])

    def get(self, timeout=None):
        if not self.items:
            raise data_loader.Empty
        return self.items.pop(0)

    def put(self, item):
        self.items.append(item)


class _CyclingLoader:
    def __init__(self, dataset, start):
        self.dataset = dataset
        self.pos = start
        self._epoch = 0

    def __iter__(self):
        return self

    def __next__(self):
        row = self.dataset[self.pos % len(self.dataset)]
        self.pos += 1
        return row


class _FakeTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def batch_decode(self, responses, skip_special_tokens=False):
        return [" ".join(map(str, r)) for r in responses]


def _dataset():
    return Dataset.from_dict(
        {
            INPUT_IDS_PROMPT_KEY: [[1, 2, 3], [4, 5], [6], [7, 8]],
            GROUND_TRUTHS_KEY: ["a", "b", "c", "d"],
            VERIFIER_SOURCE_KEY: ["math", "math", "math", "math"],
            RAW_PROMPT_KEY: ["p0", "p1", "p2", "p3"],
            "index": [0, 1, 2, 3],
            "pass_count": [4, 0, 30, 16],
            "num_samples": [32, 32, 32, 32],
        }
    )


def _result(
    prompt_id: str,
    index: int,
    successes: list[int],
    lengths: list[int],
    model_step: int = 0,
    visit: int = 0,
    k: int = 0,
) -> data_types.GenerationResult:
    """Response i of this visit is the token 100 * visit + i repeated; with k > 0 its top-k ids carry the same tag."""
    n = len(successes)
    tags = [100 * visit + i for i in range(n)]
    return data_types.GenerationResult(
        responses=[[tag] * length for tag, length in zip(tags, lengths)],
        finish_reasons=["stop"] * n,
        masks=[[1] * length for length in lengths],
        request_info=data_types.RequestInfo(
            num_calls=[0] * n,
            timeouts=[0] * n,
            tool_errors=[""] * n,
            tool_outputs=[""] * n,
            tool_runtimes=[0.0] * n,
            tool_calleds=[False] * n,
        ),
        index=index,
        prompt_id=prompt_id,
        token_statistics=data_types.TokenStatistics(
            num_prompt_tokens=3 * n, num_response_tokens=sum(lengths), generation_time=0.1
        ),
        start_time=0.0,
        logprobs=[[0.0] * length for length in lengths],
        reward_scores=[R * s for s in successes],
        reward_metrics={"time/reward": 0.0},
        model_step=model_step,
        topk_ids=[np.full((length, k), tag, dtype=np.int32) for tag, length in zip(tags, lengths)] if k else None,
        topk_logprobs=[np.full((length, k), -1.0, dtype=np.float32) for length in lengths] if k else None,
    )


def _one(pos: int) -> list[int]:
    out = [0] * N
    out[pos] = 1
    return out


class TestAccumulateAsV2(unittest.TestCase):
    def _run(self, results, num_prompts=1, cap=0.05, tau=0.3, target=2, max_age=16, rng=None):
        dataset = _dataset()
        cfg = adaptive_v2.AdaptiveV2Config(cap=cap, tau=tau, adapt_tau=False, target_successes=target)
        state = data_loader.NeverGiveUpAccumulationState(adaptive=adaptive_v2.new_state(cfg))
        prompt_q = _ListQueue()
        loader = _CyclingLoader(dataset, start=3)
        out = data_loader.accumulate_inference_batches(
            _ListQueue(results),
            types.SimpleNamespace(n=N),
            num_prompts=num_prompts,
            model_dims=None,
            tokenizer=_FakeTokenizer(),
            dataset=dataset,
            prompt_test_index_map={},
            prompt_test_difficulty_map={},
            active_sampling=True,
            filter_zero_std_samples=True,
            active_sampling_max_samples_multiplier=None,
            replenish_prompts=True,
            iter_dataloader=loader,
            param_prompt_Q=prompt_q,
            max_possible_score=R,
            show_progress_bar=False,
            never_give_up_state=state,
            maintain_pending_ngu_age=max_age,
            maintain_pending_ngu_counts=False,
            as_config=cfg,
            as_rng=np.random.default_rng(0) if rng is None else rng,
            timeout=0.01,
        )
        return out, state, prompt_q

    def test_one_success_is_held_until_the_second_then_pooled(self):
        results = [
            # prompt 0 (vendor 4/32): 1/8 -> 1 live success < 2; p = 5/40 = 12.5% > 5% -> held + retried
            _result("0_0", 0, _one(0), [5, 6, 7, 8, 9, 10, 11, 12], model_step=0, visit=1, k=4),
            # prompt 1 (vendor 0/32): 0/8 -> p = 0 -> paused
            _result("0_1", 1, [0] * N, [3] * N, visit=2, k=4),
            # prompt 2 (vendor 30/32): 8/8 -> done, nothing to contrast
            _result("0_2", 2, [1] * N, [4] * N, visit=3, k=4),
            # prompt 0 again: 0/8 -> still 1 live success; p = 5/48 > 5% -> held + retried
            _result("0_0_1", 0, [0] * N, [2] * N, model_step=1, visit=4, k=4),
            # prompt 0 again: 1/8 -> 2 live successes among 24 -> pooled group trained, done
            _result("0_0_2", 0, _one(2), [2] * N, model_step=3, visit=5, k=4),
        ]
        (combined, batch, _, stats), state, prompt_q = self._run(results)
        adv = np.asarray(stats.precomputed_advantages)
        w = 2 * 22 / 23
        # tau = 0.3 -> m = round(w / tau) = 6 failures, drawn from all 22 failures of the three visits
        self.assertEqual(stats.prompt_sample_counts, [8])
        self.assertEqual(len(adv), len(batch.scores))
        self.assertAlmostEqual(adv.sum(), 0.0, places=5)
        self.assertEqual(int((adv > 0).sum()), 2)
        np.testing.assert_allclose(adv[adv > 0], R * w / 2, rtol=1e-6)
        np.testing.assert_allclose(adv[adv < 0], -R * w / 6, rtol=1e-6)
        # both successes are in the trained group: response tags 100 (visit 1, rollout 0) and 502 (visit 5, rollout 2)
        success_tags = {combined.responses[j][0] for j in range(8) if batch.scores[j] == R}
        self.assertEqual(success_tags, {100, 502})
        # sampler top-k arrays followed their rollouts through merging and subsetting
        self.assertEqual(len(combined.topk_ids), 8)
        for j in range(8):
            self.assertEqual(int(combined.topk_ids[j][0, 0]), combined.responses[j][0])
            self.assertEqual(combined.topk_ids[j].shape[0], len(combined.responses[j]))
        # each rollout keeps the policy version that sampled it
        self.assertTrue(set(batch.model_steps) <= {0, 1, 3})
        self.assertEqual(stats.as_step_metrics["pool_visits_hist"].tolist(), [3])
        self.assertEqual(stats.as_step_metrics["pool_age_hist"].tolist(), [3])

        a = state.adaptive
        self.assertEqual((a.retries, a.done, a.pauses), (2, 2, 1))
        self.assertEqual((a.held_successes_expired, a.held_successes_discarded), (0, 0))
        self.assertIn("0_1", a.paused)
        self.assertNotIn("0_0", a.chains)
        self.assertEqual(a.visits, 5)
        self.assertEqual(a.inference_response_tokens, sum([5, 6, 7, 8, 9, 10, 11, 12]) + 3 * N + 4 * N + 2 * N + 2 * N)
        self.assertEqual(a.trained_visits, 1)
        self.assertNotIn("0_0", state.pending_results)  # the held visits were consumed

        ids = [request.prompt_id for request in prompt_q.items]
        self.assertEqual(len(ids), 5)  # one prompt out, one prompt in
        self.assertEqual((ids[0], ids[3]), ("0_0_1", "0_0_2"))
        self.assertEqual(a.fresh_prompts, 3)

    def test_two_successes_in_one_visit_train_immediately(self):
        results = [_result("0_3", 3, [1, 1, 0, 0, 0, 0, 0, 0], [3] * N)]
        (_, _, _, stats), state, _ = self._run(results)
        self.assertEqual(stats.prompt_sample_counts, [8])  # w = 12/7, m = round(5.7) = 6 = all failures
        self.assertEqual(state.adaptive.done, 1)

    def test_expected_selected_kl_gradient_matches_full_pool_for_rare_successes_and_failures(self):
        # One parameter per rollout makes a transposed or length-dependent weight visible in its own gradient.
        logits = torch.stack((torch.linspace(-0.4, 0.3, N), torch.zeros(N)), dim=-1).requires_grad_()
        logp = logits.log_softmax(-1)
        logq = (logits.detach() + torch.tensor([0.2, -0.1])).log_softmax(-1)
        lengths = torch.arange(1, N + 1)
        kl = score_centering.centering_terms(logp, logq).kl_surrogate * lengths
        full_loss = ((logp.exp() * (logp - logq)).sum(-1) * lengths).sum()
        full_gradient = torch.autograd.grad(full_loss, logits, retain_graph=True)[0]
        common = list(range(1, N - 1))
        for rare_reward in (0, 1):
            rewards = [rare_reward] + [1 - rare_reward] * len(common) + [rare_reward]
            selected_losses = []
            # tau = 0.9 retains two of the six common rollouts, with 15 equally likely subsets.
            for pair in combinations(common, 2):
                rng = Mock()
                rng.choice.return_value = np.asarray(pair)
                result = _result("0_0", 0, rewards, lengths.tolist(), visit=1)
                (selected, _, _, stats), _, _ = self._run([result], tau=0.9, rng=rng)
                rng.choice.assert_called_once()
                np.testing.assert_array_equal(rng.choice.call_args.args[0], common)
                self.assertEqual(rng.choice.call_args.kwargs, {"size": 2, "replace": False})
                indices = [response[0] - 100 for response in selected.responses]
                self.assertEqual(sorted(indices), [0, *pair, N - 1])
                weights = torch.tensor(stats.rsc_kl_weights)
                selected_losses.append((kl[indices] * weights).sum())
            expected_gradient = torch.autograd.grad(torch.stack(selected_losses).mean(), logits, retain_graph=True)[0]
            torch.testing.assert_close(expected_gradient, full_gradient, atol=2e-6, rtol=1e-5)

    def test_held_visit_expires_after_the_age_limit(self):
        results = [
            _result("0_0", 0, _one(0), [3] * N, model_step=0, visit=1),
            # 5 policy versions later: the held visit (age 5 > 2) is dropped, so this is 1 live success again
            _result("0_0_1", 0, _one(1), [3] * N, model_step=5, visit=2),
            _result("0_0_2", 0, _one(2), [3] * N, model_step=6, visit=3),
        ]
        (combined, batch, _, stats), state, _ = self._run(results, max_age=2)
        a = state.adaptive
        self.assertEqual(a.held_successes_expired, 1)
        self.assertEqual(stats.as_step_metrics["expired_successes"], 1)
        success_tags = {combined.responses[j][0] for j in range(len(batch.scores)) if batch.scores[j] == R}
        self.assertEqual(success_tags, {201, 302})  # pooled from visits 2 and 3 only
        self.assertEqual(stats.as_step_metrics["pool_visits_hist"].tolist(), [2])

    def test_pause_discards_a_held_success(self):
        results = [
            # prompt 1 (vendor 0/32): 1/8 -> p = 1/40 = 2.5% <= 5% -> paused; its success is never trained
            _result("0_1", 1, _one(0), [3] * N, visit=1),
            _result("0_3", 3, [1, 1, 1, 1, 0, 0, 0, 0], [3] * N, visit=2),
        ]
        (combined, batch, _, stats), state, _ = self._run(results)
        a = state.adaptive
        self.assertEqual((a.pauses, a.held_successes_discarded), (1, 1))
        self.assertTrue(all(tokens[0] >= 200 for tokens in combined.responses))
        self.assertNotIn("0_1", state.pending_results)

    def test_target_one_trains_at_the_first_success_with_earlier_failures_pooled(self):
        results = [
            _result("0_0", 0, [0] * N, [3] * N, visit=1),  # p = 4/40 = 10% > 5% -> held + retried
            _result("0_0_1", 0, _one(4), [3] * N, visit=2),
        ]
        (_, _, _, stats), state, _ = self._run(results, target=1)
        adv = np.asarray(stats.precomputed_advantages)
        # 1 success among 16 pooled rollouts: w = 1, m = round(1 / 0.3) = 3
        self.assertEqual(stats.prompt_sample_counts, [4])
        self.assertAlmostEqual(adv.max(), R)
        self.assertAlmostEqual(adv.sum(), 0.0, places=5)

    def test_paused_prompt_resumes_when_cap_drops(self):
        results = [
            _result("0_0", 0, [0] * N, [3] * N),  # p = 4/40 = 10% <= cap 15% -> paused
            _result("0_3", 3, [1, 1, 1, 1, 0, 0, 0, 0], [3] * N),
        ]
        (_, _, _, _), state, _ = self._run(results, cap=0.15)
        a = state.adaptive
        self.assertAlmostEqual(a.paused["0_0"].p_pos, 0.1)
        a.cap = 0.05
        adaptive_v2.rebuild_resume_queue(a)
        resumed = adaptive_v2.pop_resumable(a)
        self.assertIsNotNone(resumed)
        self.assertEqual(data_loader.next_retry_suffix(resumed.last_prompt_id), "_1")
        self.assertEqual(a.resumes, 1)

    def test_non_binary_reward_raises(self):
        bad = _result("0_0", 0, _one(0), [3] * N)
        bad.reward_scores[1] = 5.0
        with self.assertRaises(ValueError):
            self._run([bad])


class TestTopkPlumbing(unittest.TestCase):
    def test_parse_top_logprobs(self):
        top = [{"token_id:7": -0.1, "token_id:9": -2.5, "token_id:3": -4.0}, None, {"token_id:5": -0.2}]
        ids, logq = score_centering.parse_top_logprobs(top, k=2)
        self.assertEqual(ids.tolist(), [[7, 9], [0, 0], [5, 0]])
        np.testing.assert_allclose(logq[0], [-0.1, -2.5])
        self.assertTrue(np.isinf(logq[1]).all() and np.isinf(logq[2, 1]))
        with self.assertRaises(ValueError):
            score_centering.parse_top_logprobs([{"hello": -0.1}], k=2)

    def test_pack_topk_follows_pack_sequences(self):
        queries = [[11, 12], [13], [14, 15, 16]]
        responses = [[21, 22, 23], [24, 25], [26, 27, 28, 29]]
        masks = [[1] * len(r) for r in responses]
        logprobs = [[-0.5] * len(r) for r in responses]
        topk_ids = [np.stack([np.array(r), np.array(r) + 1000], axis=1) for r in responses]
        topk_logq = [np.full((len(r), 2), -0.7, dtype=np.float32) for r in responses]
        packed = pack_sequences(
            queries=queries, responses=responses, masks=masks, pack_length=8, pad_token_id=0, vllm_logprobs=logprobs
        )
        ids, logq = data_loader.pack_topk(packed.response_masks, responses, masks, topk_ids, topk_logq, 0, True)
        self.assertEqual(len(ids), len(packed.query_responses))
        for tokens, mask, pack_ids, pack_logq in zip(packed.query_responses, packed.response_masks, ids, logq):
            is_response = mask > 0
            # at response positions the first top-k id is the sampled token itself (by construction)
            self.assertTrue((pack_ids[is_response, 0] == tokens[is_response]).all())
            self.assertTrue(np.isfinite(pack_logq[is_response].numpy()).all())
            self.assertTrue(np.isinf(pack_logq[~is_response].numpy()).all())


class TestPaddingInsteadOfTruncation(unittest.TestCase):
    def test_pads_to_world_size_with_zero_loss_packs(self):
        packs = 3
        ps = PackedSequences(
            query_responses=[torch.arange(6).unsqueeze(0) for _ in range(packs)],
            attention_masks=[torch.ones(1, 6) for _ in range(packs)],
            response_masks=[torch.tensor([[0, 0, 1, 1, 2, 2]]) for _ in range(packs)],
            original_responses=[[1, 2]] * packs,
            advantages=[torch.tensor([[0.0, 0.0, 1.0, 1.0, -1.0, -1.0]]) for _ in range(packs)],
            position_ids=[torch.arange(6).unsqueeze(0) for _ in range(packs)],
            vllm_logprobs=[torch.zeros(1, 6) for _ in range(packs)],
            topk_ids=[torch.zeros(6, 2, dtype=torch.long) for _ in range(packs)],
            topk_logprobs=[torch.full((6, 2), -0.5) for _ in range(packs)],
        )
        collated = data_loader.prepare_collated_data_for_workers(ps, 2, 1, 0, pin_memory=False)
        self.assertEqual(len(collated[1].topk_ids), 2)
        self.assertEqual(tuple(collated[0].topk_logprobs[0].shape), (1, 6, 2))
        finite_packs = sum(int(torch.isfinite(t).any()) for c in collated for t in c.topk_logprobs)
        self.assertEqual(finite_packs, 3)  # the padding pack has no top-k (all -inf)
        self.assertEqual(len(collated), 2)
        self.assertEqual(len(collated[0].query_responses), 2)
        self.assertEqual(len(collated[1].query_responses), 2)
        total_mask = sum(int(m.sum()) for c in collated for m in c.response_masks)
        self.assertEqual(total_mask, 3 * int(ps.response_masks[0].sum()))


class TestProducerCheckpoint(unittest.TestCase):
    def test_resume_replays_outstanding_retries_from_last_consumed_step(self):
        # Only the first learner batch is consumed. The producer has already completed two more.
        # A finite visit cap allows an all-fail first batch, whose inference must still enter compute/cost.
        def build_actor(state=None):
            prompts = _ListQueue()
            processed = []

            def generate(timeout=None):
                request = prompts.get()
                processed.append(request.prompt_id)
                # two successes in one visit: trained at once under the hold-until-2 rule
                successes = [int(request.index == 1)] * 2 + [0] * (N - 2)
                return _result(request.prompt_id, request.index, successes, [3] * N)

            config = data_loader.StreamingDataLoaderConfig(
                as_v2=True,
                active_sampling=True,
                max_samples_multiplier=1,
                async_steps=3,
                num_unique_prompts_rollout=1,
                num_samples_per_prompt_rollout=N,
            )
            actor = data_loader.DataPreparationActor.__ray_actor_class__(
                dataset=_dataset(),
                inference_results_Q=types.SimpleNamespace(get=generate),
                param_prompt_Q=prompts,
                tokenizer=_FakeTokenizer(),
                config=config,
                generation_config=types.SimpleNamespace(n=N),
                num_training_steps=3,
                seed=0,
                per_device_train_batch_size=1,
                global_batch_size=1,
                dp_world_size=1,
                max_possible_score=R,
                actor_manager=None,
                model_dims=None,
                verbose=False,
                work_dir="/tmp",
                tool_names=[],
                run_name="test",
                model_name=None,
                base_env_config=data_types.EnvConfig(),
                initial_state=state,
            )
            return actor, processed

        original, original_ids = build_actor()
        original._data_preparation_loop()
        self.assertEqual(original.current_prepared_step, 2)
        original.get_data(0, 0)
        checkpoint = original.get_state()
        self.assertEqual(checkpoint["never_give_up_state"].adaptive.visits, 1)
        self.assertEqual(checkpoint["compute_meter"]["inference_response_tokens"], 3 * N)
        self.assertEqual(len(checkpoint["outstanding_prompt_ids"]), 3)
        self.assertIn(original_ids[0] + "_1", checkpoint["outstanding_prompt_ids"])

        resumed, replayed_ids = build_actor(checkpoint)
        resumed._data_preparation_loop()
        self.assertEqual(replayed_ids, original_ids[1:])
        original.get_data(0, 2)
        resumed.get_data(0, 2)
        np.testing.assert_equal(resumed.get_state(), original.get_state())
        self.assertGreater(resumed.metrics[2]["compute/cost"], 3 * 3 * N)
        self.assertEqual(resumed.metrics[2]["compute/inference_response_tokens"], 3 * 3 * N)
        completed, _ = build_actor(resumed.get_state())
        completed._data_preparation_loop()
        self.assertEqual(completed.param_prompt_Q.items, [])


@pytest.mark.parametrize("arm", ["asv2", "ngu", "grpo"])
def test_pooled_kl_weights_follow_tokens_through_worker_batches(arm, tmp_path):
    prompts = _ListQueue()
    visits = []

    def generate(timeout=None):
        request = prompts.get()
        visits.append(request.prompt_id)
        rare_index = 0 if len(visits) == 1 else N - 1
        result = _result(request.prompt_id, request.index, _one(rare_index), [3, 4] * 4, visit=len(visits), k=2)
        for mask in result.masks:
            mask[1] = 0  # tool token in every completion
        return result

    config = data_loader.StreamingDataLoaderConfig(
        as_v2=arm == "asv2",
        never_give_up=0.875 if arm == "ngu" else 0.0,
        as_adapt_tau=False,
        async_steps=1,
        num_unique_prompts_rollout=1,
        num_samples_per_prompt_rollout=N,
        active_sampling=True,
        max_prompt_token_length=3,
        response_length=4,
        pack_length=7,
        mask_tool_use=True,
    )
    actor = data_loader.DataPreparationActor.__ray_actor_class__(
        dataset=_dataset().select([0]),
        inference_results_Q=types.SimpleNamespace(get=generate),
        param_prompt_Q=prompts,
        tokenizer=_FakeTokenizer(),
        config=config,
        generation_config=types.SimpleNamespace(n=N),
        num_training_steps=1,
        seed=0,
        per_device_train_batch_size=2,
        global_batch_size=1,
        dp_world_size=3,
        max_possible_score=R,
        actor_manager=None,
        model_dims=None,
        verbose=False,
        work_dir=str(tmp_path),
        tool_names=[],
        run_name="kl-weights",
        model_name=None,
        base_env_config=data_types.EnvConfig(),
    )
    actor._data_preparation_loop()
    assert len(visits) == (2 if arm == "asv2" else 1)
    rare_tags = {100, 207}  # one success on each of two AS-v2 visits
    seen = set()
    dummy_packs = 0
    for rank in range(3):
        batch = actor.get_data(rank, 0)["batch"]
        if arm != "asv2":
            assert batch.rsc_kl_weights == []
        for i, (tokens, mask, heads) in enumerate(
            zip(batch.query_responses, batch.response_masks, batch.topk_ids, strict=True)
        ):
            active = mask.bool()
            dummy_packs += int((~active.any(dim=-1)).sum())
            seen.update(tokens[active].tolist())
            torch.testing.assert_close(heads[..., 0][active].long(), tokens[active].long())
            if arm == "asv2":
                weights = batch.rsc_kl_weights[i]
                assert weights.shape == tokens.shape
                expected = torch.zeros_like(weights)  # prompt, tool, padding, and dummy positions
                expected[active] = 14 / 6  # six of fourteen common rollouts from the pooled visits
                expected[active & ((tokens == 100) | (tokens == 207))] = 1
                torch.testing.assert_close(weights, expected)
    assert dummy_packs == 1
    assert len(seen) == N
    if arm == "asv2":
        assert rare_tags <= seen


@pytest.mark.parametrize("arm", ["asv2", "ngu", "grpo"])
@pytest.mark.parametrize("seed", range(5))
def test_out_of_order_restart_matches_uninterrupted_batches(arm, seed, tmp_path):
    steps = 12

    def run(state=None):
        prompts = _ListQueue()
        completed = []

        def priority(request):
            return hashlib.sha256(f"{seed}:{request.prompt_id}".encode()).digest()

        def generate(timeout=None):
            request = min(prompts.items, key=priority)
            prompts.items.remove(request)
            completed.append(request.prompt_id)
            rng = np.random.default_rng(int.from_bytes(priority(request)[:8], "little"))
            pass_rate = [0.015, 0.17, 0.88, 0.5][request.index]
            rewards = (rng.random(N) < pass_rate).astype(int).tolist()
            return _result(request.prompt_id, request.index, rewards, rng.integers(1, 10, N).tolist())

        config = data_loader.StreamingDataLoaderConfig(
            as_v2=arm == "asv2",
            never_give_up=0.875 if arm == "ngu" else 0.0,
            async_steps=steps,
            num_unique_prompts_rollout=1,
            num_samples_per_prompt_rollout=N,
            active_sampling=True,
            max_samples_multiplier=2,
        )
        actor = data_loader.DataPreparationActor.__ray_actor_class__(
            dataset=_dataset(),
            inference_results_Q=types.SimpleNamespace(get=generate),
            param_prompt_Q=prompts,
            tokenizer=_FakeTokenizer(),
            config=config,
            generation_config=types.SimpleNamespace(n=N),
            num_training_steps=steps,
            seed=seed,
            per_device_train_batch_size=1,
            global_batch_size=1,
            dp_world_size=1,
            max_possible_score=R,
            actor_manager=None,
            model_dims=None,
            verbose=False,
            work_dir=str(tmp_path),
            tool_names=[],
            run_name="stress",
            model_name=None,
            base_env_config=data_types.EnvConfig(),
            initial_state=state,
        )
        actor._data_preparation_loop()
        return actor, completed

    uninterrupted, requests = run()
    checkpoint_step = seed + 2
    uninterrupted.get_data(0, checkpoint_step)
    resumed, replay = run(uninterrupted.get_state())
    assert replay and replay == requests[-len(replay) :]
    for step in range(checkpoint_step + 1, steps):
        expected = uninterrupted.get_data(0, step)["batch"]
        actual = resumed.get_data(0, step)["batch"]
        for attribute in ("query_responses", "advantages", "response_masks"):
            for left, right in zip(getattr(expected, attribute), getattr(actual, attribute), strict=True):
                torch.testing.assert_close(left, right)
    np.testing.assert_equal(resumed.get_state(), uninterrupted.get_state())


if __name__ == "__main__":
    unittest.main()
