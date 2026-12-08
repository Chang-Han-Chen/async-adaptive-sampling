"""Budgeted adaptive sampling, version 2 ("AS-v2").

This module holds the pure logic of the algorithm so it can be unit tested without Ray, vLLM or GPUs. The
async plumbing lives in ``open_instruct/data_loader.py`` (search for ``as_v2``).

The algorithm, in four rules
----------------------------
A *visit* is one group of ``n`` rollouts for a prompt (``n = num_samples_per_prompt_rollout``).

1. **Sampler (hold and pool).** A prompt's visits are *held*, untrained, until its *live pool* contains
   ``target_successes`` successes (default 2). The live pool is the new visit plus the held visits that were
   dispatched at most ``as_max_visit_age`` policy versions before it. After every visit we update the posterior
   pass rate

       p_pos = (s_i + N_i) / (n0_i + M_i)

   where the prior (for example from a data vendor) saw ``s_i`` successes in ``n0_i`` draws, and all our visits so
   far produced ``N_i`` successes in ``M_i`` rollouts. Then:

   * live successes ``>= target_successes`` -> the live pool is trained as **one group**; the prompt is **done**.
   * else ``p_pos > cap``                    -> the visit is held and the prompt is **retried** (back of the queue).
   * else                                    -> **pause**: held visits are discarded; resumed if ``cap`` drops.

   So a prompt with a single success is never trained on until a second success corroborates it.

2. **Advantages.** A group (one visit, or several pooled visits) with ``K`` successes among ``M`` rollouts is a
   contrast: for binary rewards the leave-one-out (RLOO) gradient is exactly

       w * (mean score of successes - mean score of failures),   w = K (M - K) / (M - 1).

3. **Training subset.** Keep every rollout of the rarer outcome. From the common outcome keep
   ``m = clamp(round(w / tau), 1, n_common)`` rollouts chosen uniformly at random. Coefficients are
   ``+-w / (count kept on that side)``, so they sum to exactly zero in every group, and the subset mean is unbiased
   for the full mean for any ``m >= 1``. Groups with a single outcome (all-pass / all-fail) are never trained.

4. **Two knobs from running averages.**

   * ``tau = sqrt(c * vbar / kbar)``, with ``vbar`` the running average of ``A^2 L / q`` and ``kbar`` the running
     average of ``L (1 + c q)`` over sampled rollouts (``c`` = cost of training one token relative to sampling it,
     default 3). This is the variance-optimal train-vs-sample trade-off at fixed compute.
   * ``cap <- cap * exp(eta * (chat - b*) / b*)`` where ``chat`` is compute spent per fresh prompt started and
     ``b*`` the budgeted compute per fresh prompt (optional; with no target the cap is fixed).

What is and is not guaranteed
-----------------------------
Every decision here (hold, pool, retry, pause, expire, and which common-outcome rollouts are kept) depends only on
success counts and timing, never on the content of a rollout. For binary rewards, given the counts, the successes
of a visit are therefore still i.i.d. draws from its sampler's correct answers and the failures from its wrong
answers, so a group's expected contrast is a positive multiple of ``grad p_i`` when all of its rollouts come from
one policy version, and a positive combination of the per-version terms when a pool spans several. Hence **each
prompt's gradient direction is exact for the policy that sampled it**; the rules only set how much each prompt
weighs. That weight is roughly the number of rollouts spent on the prompt: about ``2 / p`` on hard prompts with the
default target of two successes, which is about a ``2 log p`` objective.

Not covered here: the learner has usually moved on since the rollouts were sampled. That staleness is handled in
the loss (truncated importance sampling + score centering, see ``score_centering.py``). Known limitations of the
sampler are listed in ``AS_V2.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Decision = Literal["done", "retry", "pause"]


@dataclass
class AdaptiveV2Config:
    """Settings of the algorithm. Mirrors the ``as_*`` fields of ``StreamingDataLoaderConfig``."""

    target_successes: int = 2
    cap: float = 0.02
    cap_min: float = 1e-3
    cap_max: float = 0.5
    cost_per_prompt_target: float | None = None
    cap_lr: float = 0.1
    tau: float = 0.3
    adapt_tau: bool = True
    tau_min: float = 0.02
    tau_max: float = 1.0
    tau_ema: float = 0.9
    train_cost_multiplier: float = 3.0
    prior_scale: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.target_successes < 1:
            raise ValueError(f"target_successes must be >= 1, got {self.target_successes}")
        if not 0.0 <= self.cap_min <= self.cap <= self.cap_max <= 1.0:
            raise ValueError(
                f"need 0 <= cap_min <= cap <= cap_max <= 1, got {self.cap_min}, {self.cap}, {self.cap_max}"
            )
        if not 0.0 < self.tau_min <= self.tau <= self.tau_max:
            raise ValueError(f"need 0 < tau_min <= tau <= tau_max, got {self.tau_min}, {self.tau}, {self.tau_max}")
        if not 0.0 <= self.tau_ema < 1.0:
            raise ValueError(f"tau_ema must be in [0, 1), got {self.tau_ema}")
        if self.train_cost_multiplier <= 0:
            raise ValueError(f"train_cost_multiplier must be > 0, got {self.train_cost_multiplier}")
        if self.prior_scale <= 0:
            raise ValueError(f"prior_scale must be > 0, got {self.prior_scale}")
        if self.cost_per_prompt_target is not None and self.cost_per_prompt_target <= 0:
            raise ValueError(f"cost_per_prompt_target must be > 0, got {self.cost_per_prompt_target}")


@dataclass
class ChainStats:
    """Our own observations of one prompt within one epoch (a "retry chain")."""

    successes: int = 0
    rollouts: int = 0
    visits: int = 0


@dataclass
class PausedPrompt:
    """A prompt that was paused because its posterior pass rate fell to the cap or below.

    It keeps what is needed to requeue the prompt if the cap later drops below ``p_pos``.
    """

    index: int
    epoch: int
    last_prompt_id: str
    p_pos: float


@dataclass
class AdaptiveV2State:
    """Everything the algorithm carries across steps. Checkpointed with the data-prep actor."""

    tau: float
    cap: float
    chains: dict[str, ChainStats] = field(default_factory=dict)
    paused: dict[str, PausedPrompt] = field(default_factory=dict)
    resume_queue: list[str] = field(default_factory=list)
    # Running averages for tau (exponential moving averages of per-step sums).
    ema_v_sum: float = 0.0
    ema_k_sum: float = 0.0
    step_v_sum: float = 0.0
    step_k_sum: float = 0.0
    # Cumulative compute meter, in tokens. Cost = inference + c * trained (response tokens).
    inference_response_tokens: int = 0
    inference_prompt_tokens: int = 0
    trained_response_tokens: int = 0
    trained_prompt_tokens: int = 0
    fresh_prompts: int = 0
    # Cumulative event counters.
    visits: int = 0
    trained_visits: int = 0
    done: int = 0
    retries: int = 0
    pauses: int = 0
    resumes: int = 0
    held_successes_expired: int = 0
    held_successes_discarded: int = 0
    rng_state: dict | None = None

    def cost(self, train_cost_multiplier: float) -> float:
        """Compute spent so far, in token-equivalents: generated + ``c`` * trained response tokens."""
        return float(self.inference_response_tokens + train_cost_multiplier * self.trained_response_tokens)


def new_state(config: AdaptiveV2Config) -> AdaptiveV2State:
    """Fresh state at the start of a run: tau and cap at their configured initial values."""
    return AdaptiveV2State(tau=config.tau, cap=config.cap)


def make_rng(state: AdaptiveV2State, config: AdaptiveV2Config) -> np.random.Generator:
    """Generator for the training-subset draws, restored from ``state.rng_state`` after a restart."""
    rng = np.random.default_rng(config.seed)
    if state.rng_state is not None:
        rng.bit_generator.state = state.rng_state
    return rng


# --------------------------------------------------------------------------------------------------------------
# Rule 1: the sampler
# --------------------------------------------------------------------------------------------------------------


def posterior_pass_rate(
    vendor_successes: float, vendor_total: float, successes: int, rollouts: int, prior_scale: float = 1.0
) -> float:
    """p_pos = (s + N) / (n0 + M), with the vendor counts optionally shrunk by ``prior_scale``."""
    s = prior_scale * float(vendor_successes)
    n0 = prior_scale * float(vendor_total)
    if not math.isfinite(n0) or not 0 <= s <= n0:
        raise ValueError(f"invalid vendor prior: {vendor_successes} successes in {vendor_total} draws")
    denom = n0 + rollouts
    if denom <= 0:
        raise ValueError("posterior is undefined: no vendor draws and no rollouts")
    return (s + successes) / denom


def decide_after_visit(successes: int, p_pos: float, cap: float, target_successes: int) -> Decision:
    """Rule 1. ``successes`` is the number of successes in the prompt's live pool after the new visit.

    ``"done"``: train the pool now. ``"retry"``: hold the visit and requeue the prompt. ``"pause"``: stop
    spending on the prompt for now.
    """
    if successes >= target_successes:
        return "done"
    if p_pos > cap:
        return "retry"
    return "pause"


# --------------------------------------------------------------------------------------------------------------
# Rules 2 + 3: RLOO contrast over one group, with an unbiased, zero-sum training subset
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Selection:
    """The training subset of one group and its advantage coefficients.

    A *group* is whatever is trained together: a single visit, or a prompt's pooled visits.
    """

    keep_indices: np.ndarray
    """Indices (into the group's rollouts) that are trained, sorted ascending."""
    coefficients: np.ndarray
    """Advantage coefficient of each kept rollout (aligned with ``keep_indices``), in reward units."""
    inclusion_probs: np.ndarray
    """q_t for every rollout of the group (0 for a single-outcome group)."""
    abs_rloo_advantages: np.ndarray
    """|A_t| of the full-group RLOO advantage for every rollout, in success-indicator units."""
    num_successes: int
    num_common_kept: int


def contrast_select(
    successes: np.ndarray, tau: float, rng: np.random.Generator, reward_scale: float = 1.0
) -> Selection:
    """Choose which rollouts of one group to train, and their advantage coefficients (rules 2 and 3).

    ``successes`` is a boolean array over the group's ``n`` rollouts (one visit, or a prompt's pooled visits).
    Every rollout of the rarer outcome is kept; ``m = clamp(round(w / tau), 1, n_common)`` rollouts of the common
    outcome are drawn uniformly without replacement. A single-outcome group returns an empty selection.
    """
    successes = np.asarray(successes, dtype=bool)
    n = successes.size
    if n < 2:
        raise ValueError("a visit needs at least 2 rollouts")
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    k = int(successes.sum())
    if k == 0 or k == n:
        return Selection(
            keep_indices=np.zeros(0, dtype=np.int64),
            coefficients=np.zeros(0, dtype=np.float64),
            inclusion_probs=np.zeros(n, dtype=np.float64),
            abs_rloo_advantages=np.zeros(n, dtype=np.float64),
            num_successes=k,
            num_common_kept=0,
        )

    w = k * (n - k) / (n - 1)
    success_idx = np.flatnonzero(successes)
    failure_idx = np.flatnonzero(~successes)
    if k <= n - k:
        rare_idx, common_idx, rare_sign = success_idx, failure_idx, 1.0
    else:
        rare_idx, common_idx, rare_sign = failure_idx, success_idx, -1.0

    n_common = common_idx.size
    m = int(min(n_common, max(1, round(w / tau))))
    picked = np.sort(rng.choice(common_idx, size=m, replace=False))

    keep = np.concatenate([rare_idx, picked])
    coef = np.concatenate([np.full(rare_idx.size, rare_sign * w / rare_idx.size), np.full(m, -rare_sign * w / m)])
    order = np.argsort(keep)
    keep = keep[order]
    coef = coef[order] * reward_scale

    q = np.zeros(n, dtype=np.float64)
    q[rare_idx] = 1.0
    q[common_idx] = m / n_common
    abs_adv = np.where(successes, (n - k) / (n - 1), k / (n - 1)).astype(np.float64)
    return Selection(
        keep_indices=keep,
        coefficients=coef,
        inclusion_probs=q,
        abs_rloo_advantages=abs_adv,
        num_successes=k,
        num_common_kept=m,
    )


def visit_tau_statistics(
    selection: Selection, response_lengths: np.ndarray, train_cost_multiplier: float
) -> tuple[float, float]:
    """Sums over one group of ``A^2 L / q`` (variance) and ``L (1 + c q)`` (compute), for the tau controller."""
    lengths = np.asarray(response_lengths, dtype=np.float64)
    q = selection.inclusion_probs
    a2 = selection.abs_rloo_advantages**2
    trained_mask = q > 0
    v_sum = float(np.sum(a2[trained_mask] * lengths[trained_mask] / q[trained_mask]))
    k_sum = float(np.sum(lengths * (1.0 + train_cost_multiplier * q)))
    return v_sum, k_sum


# --------------------------------------------------------------------------------------------------------------
# Rule 4: the two controllers
# --------------------------------------------------------------------------------------------------------------


def update_tau(state: AdaptiveV2State, config: AdaptiveV2Config) -> float:
    """Fold this step's sums into the running averages and move tau toward sqrt(c vbar / kbar)."""
    beta = config.tau_ema
    if state.ema_k_sum == 0.0:
        state.ema_v_sum, state.ema_k_sum = state.step_v_sum, state.step_k_sum
    else:
        state.ema_v_sum = beta * state.ema_v_sum + (1 - beta) * state.step_v_sum
        state.ema_k_sum = beta * state.ema_k_sum + (1 - beta) * state.step_k_sum
    state.step_v_sum = 0.0
    state.step_k_sum = 0.0
    if config.adapt_tau and state.ema_k_sum > 0 and state.ema_v_sum > 0:
        target = math.sqrt(config.train_cost_multiplier * state.ema_v_sum / state.ema_k_sum)
        state.tau = float(np.clip(0.5 * state.tau + 0.5 * target, config.tau_min, config.tau_max))
    return state.tau


def update_cap(state: AdaptiveV2State, config: AdaptiveV2Config) -> bool:
    """Dual ascent on the budget. Returns True if the cap went down (paused prompts may now resume)."""
    if config.cost_per_prompt_target is None or state.fresh_prompts == 0:
        return False
    c_hat = state.cost(config.train_cost_multiplier) / state.fresh_prompts
    b_star = config.cost_per_prompt_target
    exponent = float(np.clip(config.cap_lr * (c_hat - b_star) / b_star, -0.5, 0.5))
    old = state.cap
    state.cap = float(np.clip(old * math.exp(exponent), config.cap_min, config.cap_max))
    if state.cap < old:
        rebuild_resume_queue(state)
        return True
    return False


def rebuild_resume_queue(state: AdaptiveV2State) -> None:
    """Paused prompts whose p_pos now exceeds the cap, highest p_pos first."""
    resumable = [(p.p_pos, cid) for cid, p in state.paused.items() if p.p_pos > state.cap]
    resumable.sort(reverse=True)
    state.resume_queue = [cid for _, cid in resumable]


def pop_resumable(state: AdaptiveV2State) -> PausedPrompt | None:
    """Take the next paused prompt whose ``p_pos`` still exceeds the cap, or ``None`` if there is none."""
    while state.resume_queue:
        chain_id = state.resume_queue.pop(0)
        paused = state.paused.get(chain_id)
        if paused is not None and paused.p_pos > state.cap:
            del state.paused[chain_id]
            state.resumes += 1
            return paused
    return None
