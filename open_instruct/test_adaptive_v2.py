"""CPU tests for the AS-v2 logic (open_instruct/adaptive_v2.py). Run: uv run pytest open_instruct/test_adaptive_v2.py"""

from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pytest

from open_instruct import adaptive_v2 as av2


def rloo_gradient(rewards: np.ndarray, scores: np.ndarray) -> float:
    """Exact full-visit RLOO gradient sum_t (r_t - mean of the other rewards) * score_t."""
    n = rewards.size
    baselines = (rewards.sum() - rewards) / (n - 1)
    return float(np.sum((rewards - baselines) * scores))


# --------------------------------------------------------------------------------------------- contrast selection


def test_one_success_in_32_keeps_success_and_five_failures():
    successes = np.zeros(32, dtype=bool)
    successes[13] = True
    sel = av2.contrast_select(successes, tau=0.21, rng=np.random.default_rng(0), reward_scale=10.0)
    assert sel.keep_indices.size == 6
    assert 13 in sel.keep_indices
    coef = dict(zip(sel.keep_indices.tolist(), sel.coefficients.tolist()))
    assert coef[13] == pytest.approx(10.0)
    for idx, c in coef.items():
        if idx != 13:
            assert c == pytest.approx(-2.0)
    assert sel.coefficients.sum() == pytest.approx(0.0, abs=1e-12)


def test_four_successes_in_32():
    successes = np.zeros(32, dtype=bool)
    successes[:4] = True
    sel = av2.contrast_select(successes, tau=0.36, rng=np.random.default_rng(1))
    w = 4 * 28 / 31
    assert sel.num_common_kept == 10
    assert set(range(4)) <= set(sel.keep_indices.tolist())
    pos = sel.coefficients[sel.coefficients > 0]
    neg = sel.coefficients[sel.coefficients < 0]
    assert pos == pytest.approx(np.full(4, w / 4))
    assert neg == pytest.approx(np.full(10, -w / 10))


@pytest.mark.parametrize("k", [1, 2, 5, 16, 27, 31])
@pytest.mark.parametrize("tau", [0.05, 0.21, 0.5, 2.0])
def test_zero_sum_and_rare_side_always_kept(k, tau):
    rng = np.random.default_rng(k)
    for _ in range(50):
        successes = np.zeros(32, dtype=bool)
        successes[rng.choice(32, size=k, replace=False)] = True
        sel = av2.contrast_select(successes, tau=tau, rng=rng)
        assert sel.coefficients.sum() == pytest.approx(0.0, abs=1e-12)
        rare = successes if k <= 32 - k else ~successes
        assert set(np.flatnonzero(rare).tolist()) <= set(sel.keep_indices.tolist())
        assert sel.num_common_kept >= 1


@pytest.mark.parametrize("k", [0, 32])
def test_zero_advantage_visit_is_not_trained(k):
    successes = np.zeros(32, dtype=bool)
    successes[:k] = True
    sel = av2.contrast_select(successes, tau=0.2, rng=np.random.default_rng(0))
    assert sel.keep_indices.size == 0
    assert np.all(sel.inclusion_probs == 0)


@pytest.mark.parametrize("n,k,tau", [(32, 1, 0.21), (32, 4, 0.36), (16, 3, 0.25), (8, 6, 0.4), (32, 16, 0.4)])
def test_subsampled_estimate_is_unbiased_for_full_rloo(n, k, tau):
    """Average of sum_kept coef * score over many draws equals the full-visit RLOO gradient."""
    rng = np.random.default_rng(123)
    successes = np.zeros(n, dtype=bool)
    successes[rng.choice(n, size=k, replace=False)] = True
    scores = rng.normal(size=n) + 0.7  # arbitrary per-rollout "scores", correlated offset on purpose
    target = rloo_gradient(successes.astype(float), scores)
    draws = 40000
    estimates = np.empty(draws)
    for d in range(draws):
        sel = av2.contrast_select(successes, tau=tau, rng=rng)
        estimates[d] = float(np.sum(sel.coefficients * scores[sel.keep_indices]))
    se = estimates.std() / np.sqrt(draws) + 1e-12
    assert abs(estimates.mean() - target) < 5 * se + 1e-9


def test_inclusion_probability_matches_q():
    n, tau = 32, 0.21
    successes = np.zeros(n, dtype=bool)
    successes[0] = True
    rng = np.random.default_rng(7)
    counts = np.zeros(n)
    draws = 20000
    for _ in range(draws):
        sel = av2.contrast_select(successes, tau=tau, rng=rng)
        counts[sel.keep_indices] += 1
    q = sel.inclusion_probs
    assert counts[0] / draws == 1.0
    assert counts[1:] / draws == pytest.approx(q[1:], abs=0.01)


def test_exact_mean_coefficients_for_every_subset_in_small_visits():
    """Enumerate every possible selection. Each rollout must recover its full RLOO coefficient in expectation."""
    for n in range(2, 9):
        for k in range(1, n):
            success = np.arange(n) < k
            common = np.flatnonzero(~success if k <= n - k else success)
            rewards = success.astype(float) * 10
            full = rewards - (rewards.sum() - rewards) / (n - 1)
            for m in range(1, len(common) + 1):
                tau = k * (n - k) / ((n - 1) * m)
                coefficients = []
                for indices in combinations(common, m):
                    rng = Mock()
                    rng.choice.return_value = np.asarray(indices)
                    selected = av2.contrast_select(success, tau, rng, reward_scale=10)
                    (population,) = rng.choice.call_args.args
                    np.testing.assert_array_equal(population, common)
                    assert rng.choice.call_args.kwargs == {"size": m, "replace": False}
                    draw = np.zeros(n)
                    draw[selected.keep_indices] = selected.coefficients
                    assert abs(draw.sum()) < 1e-12
                    coefficients.append(draw)
                np.testing.assert_allclose(np.mean(coefficients, axis=0), full, atol=1e-12)


# --------------------------------------------------------------------------------------------- sampler


def test_retry_rule_example_from_the_design():
    cap = 0.05
    # vendor 8/128, first visit 0/32 -> 8/160 = 5% -> paused
    p = av2.posterior_pass_rate(8, 128, successes=0, rollouts=32)
    assert p == pytest.approx(0.05)
    assert av2.decide_after_visit(0, p, cap, target_successes=2) == "pause"
    # first visit 1/32 -> 9/160 = 5.6% -> retry
    p = av2.posterior_pass_rate(8, 128, successes=1, rollouts=32)
    assert av2.decide_after_visit(1, p, cap, target_successes=2) == "retry"
    # one more success later -> done, regardless of p_pos
    assert av2.decide_after_visit(2, 0.0, cap, target_successes=2) == "done"


def test_prior_scale_weakens_vendor_counts():
    strong = av2.posterior_pass_rate(16, 128, successes=0, rollouts=32)
    weak = av2.posterior_pass_rate(16, 128, successes=0, rollouts=32, prior_scale=0.25)
    assert weak < strong


@pytest.mark.parametrize("successes,total", [(float("nan"), 32), (1, float("inf")), (-1, 32), (33, 32)])
def test_malformed_prior_cannot_silently_change_retry_decision(successes, total):
    with pytest.raises(ValueError, match="vendor prior"):
        av2.posterior_pass_rate(successes, total, successes=0, rollouts=16)


def test_sampler_plus_subsampling_is_unbiased_for_weighted_objective():
    """Bernoulli toy: theta = p, score(success) = 1/p, score(failure) = -1/(1-p), so grad p = 1.

    With retries decided from past data only, E[sum over visits of the trained estimate] = E[rollouts] * grad p.
    """
    rng = np.random.default_rng(2026)
    n, p_true, cap, target = 16, 0.06, 0.03, 2
    vendor_s, vendor_n = 2, 32
    trials = 20000
    grad_sums = np.empty(trials)
    rollout_counts = np.empty(trials)
    for t in range(trials):
        successes_total, rollouts_total, grad = 0, 0, 0.0
        while True:
            succ = rng.random(n) < p_true
            scores = np.where(succ, 1.0 / p_true, -1.0 / (1.0 - p_true))
            sel = av2.contrast_select(succ, tau=0.25, rng=rng)
            grad += float(np.sum(sel.coefficients * scores[sel.keep_indices]))
            successes_total += int(succ.sum())
            rollouts_total += n
            p_pos = av2.posterior_pass_rate(vendor_s, vendor_n, successes_total, rollouts_total)
            if av2.decide_after_visit(successes_total, p_pos, cap, target) != "retry":
                break
        grad_sums[t] = grad
        rollout_counts[t] = rollouts_total
    # RLOO with n rollouts estimates n * grad p per visit; the toy's grad p is 1.
    ratio = grad_sums.mean() / rollout_counts.mean()
    se = grad_sums.std() / np.sqrt(trials) / rollout_counts.mean()
    assert abs(ratio - 1.0) < 5 * se


# --------------------------------------------------------------------------------------------- controllers


def test_tau_controller_settles_near_design_value():
    """Half the visits have zero advantage, the rest are 1/32, equal lengths -> tau ~ 0.21 (design note)."""
    cfg = av2.AdaptiveV2Config(tau=0.4, tau_ema=0.5)
    state = av2.new_state(cfg)
    rng = np.random.default_rng(0)
    for _ in range(60):
        for _ in range(8):
            succ = np.zeros(32, dtype=bool)
            succ[0] = True
            sel = av2.contrast_select(succ, tau=state.tau, rng=rng)
            v, k = av2.visit_tau_statistics(sel, np.ones(32), cfg.train_cost_multiplier)
            state.step_v_sum += v
            state.step_k_sum += k
            sel0 = av2.contrast_select(np.zeros(32, dtype=bool), tau=state.tau, rng=rng)
            v, k = av2.visit_tau_statistics(sel0, np.ones(32), cfg.train_cost_multiplier)
            state.step_v_sum += v
            state.step_k_sum += k
        av2.update_tau(state, cfg)
    assert 0.17 < state.tau < 0.26


def test_cap_controller_direction_and_resume_queue():
    cfg = av2.AdaptiveV2Config(cap=0.05, cost_per_prompt_target=1000.0)
    state = av2.new_state(cfg)
    state.fresh_prompts = 10
    state.inference_response_tokens = 20000  # cost per prompt 2000 > 1000 -> overspending
    assert av2.update_cap(state, cfg) is False
    assert state.cap > 0.05

    state.cap = 0.05
    state.inference_response_tokens = 2000  # cost per prompt 200 < 1000 -> underspending
    state.paused["0_1"] = av2.PausedPrompt(index=1, epoch=0, last_prompt_id="0_1", p_pos=0.049)
    state.paused["0_2"] = av2.PausedPrompt(index=2, epoch=0, last_prompt_id="0_2_1", p_pos=0.01)
    assert av2.update_cap(state, cfg) is True
    assert state.cap < 0.049
    resumed = av2.pop_resumable(state)
    assert resumed is not None and resumed.index == 1
    assert av2.pop_resumable(state) is None
    assert "0_2" in state.paused


def test_fixed_cap_without_budget_target():
    cfg = av2.AdaptiveV2Config(cap=0.02)
    state = av2.new_state(cfg)
    state.fresh_prompts = 5
    state.inference_response_tokens = 10**9
    assert av2.update_cap(state, cfg) is False
    assert state.cap == 0.02


def test_cap_rising_before_dequeue_preserves_paused_prompt():
    state = av2.new_state(av2.AdaptiveV2Config(cap=0.04))
    prompt = av2.PausedPrompt(index=9, epoch=0, last_prompt_id="0_9", p_pos=0.049)
    state.paused["0_9"] = prompt
    av2.rebuild_resume_queue(state)
    state.cap = 0.05
    assert av2.pop_resumable(state) is None
    assert state.paused == {"0_9": prompt}
    state.cap = 0.04
    av2.rebuild_resume_queue(state)
    assert av2.pop_resumable(state) == prompt
    assert av2.pop_resumable(state) is None
    assert state.resumes == 1
