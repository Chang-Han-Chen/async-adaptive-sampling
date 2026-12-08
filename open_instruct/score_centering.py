"""Score centering (SC) and regularized score centering (RSC = SC + reverse KL) for stale / off-policy rollouts.

References: "Score Centering Stabilizes Off-policy Reinforcement Learning" (arXiv 2609.20807) and "Regularized Score
Centering" (arXiv 2611.21791). Pure torch, CPU-testable. The training loop (grpo_fast.py) adds these terms to the
existing TIS-weighted policy-gradient loss.

Notation at one position (prefix h), all sums over the vocabulary:
    mu(a)      sampler (behavior) probability, logged by vLLM for its top-k tokens
    pi(a)      current learner probability (detached copy: pibar)
    psi(a)     grad log pi(a)
    rho(a)     pibar(a) / mu(a), clipped to [tis_low, tis_high] for the reward term and to [0, kl_cap] for the KL term

RSC update per sampled token a_t with advantage A (Eq. 7 of the RSC paper):
    A * ( rho(a_t) psi(a_t) - E_mu[rho psi] )  -  beta * E_mu[rho_kl log(rho_kl) psi]

The second and third terms need the sampler's whole distribution. vLLM gives its top-k tokens ("head", H). Following
the top-k + modeled-tail approach of the SC paper, the sampler's remaining mass m_tail = 1 - sum_H mu is spread over
the tail in proportion to the learner's own probabilities. Because sum_a pibar(a) psi(a) = 0, every tail sum reduces to
a sum over the head:  sum_tail pibar psi = - sum_H pibar psi.  So both expectations become weighted sums of
log pi(a) over the head tokens only, with detached weights:

    E_mu[rho psi]            ->  sum_H [ mu rho  -  c_tail * pibar ] psi,      c_tail = rho_tail * m_tail / P_tail
    E_mu[rho_k log rho_k psi] ->  sum_H [ mu rho_k log rho_k  -  g_tail * pibar ] psi,
                                                              g_tail = rho_k,tail log(rho_k,tail) * m_tail / P_tail
with P_tail = 1 - sum_H pibar and rho_tail = P_tail / m_tail (clipped like rho).

Properties (tested): when learner == sampler both weight vectors are exactly zero (on-policy SC is a no-op), and with
unclipped rho the centering weights are exactly zero (full importance sampling needs no centering).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_EPS = 1e-6
_MAX_TAIL_COEF = 10.0


@dataclass
class CenteringTerms:
    center: torch.Tensor
    """[B, T] sum_H w_center(a) * log pi(a). Add  +advantage * center  to the per-token loss."""
    kl_surrogate: torch.Tensor
    """[B, T] sum_H w_kl(a) * log pi(a); its gradient is grad KL(pi || mu). Add  +beta * kl_surrogate."""
    kl_value: torch.Tensor
    """[B, T] detached estimate of KL(pi || mu) per position (for logging)."""
    tail_mass: torch.Tensor
    """[B, T] detached sampler mass outside the logged top-k (for logging)."""


def centering_terms(
    learner_logp_topk: torch.Tensor,
    sampler_logq_topk: torch.Tensor,
    tis_low: float = 0.0,
    tis_high: float = 2.0,
    kl_cap: float = 2.0,
) -> CenteringTerms:
    """Compute the SC centering term and the reverse-KL surrogate at every position.

    Args:
        learner_logp_topk: [B, T, k] learner log-probs (with grad) at the sampler's top-k token ids.
        sampler_logq_topk: [B, T, k] sampler log-probs at those ids; ``-inf`` marks an unused slot. A position whose
            slots are all ``-inf`` (prompt tokens, tool tokens) gets zero terms.
        tis_low, tis_high: clip range of the importance ratio in the reward term. ``tis_low = tis_high = 1`` is SC
            without importance sampling.
        kl_cap: upper cap on the ratio inside the KL term.
    """
    valid = torch.isfinite(sampler_logq_topk)
    logq = torch.where(valid, sampler_logq_topk, torch.zeros_like(sampler_logq_topk)).float()
    logp = torch.where(valid, learner_logp_topk, torch.zeros_like(learner_logp_topk)).float()
    with torch.no_grad():
        mu = torch.exp(logq) * valid
        pibar = torch.exp(logp) * valid
        has_head = valid.any(dim=-1)
        m_tail = (1.0 - mu.sum(dim=-1)).clamp(0.0, 1.0)
        p_tail = (1.0 - pibar.sum(dim=-1)).clamp(0.0, 1.0)
        tail_on = (m_tail > _EPS) & has_head
        rho = torch.where(valid, torch.exp((logp - logq).clamp(-10.0, 10.0)), torch.ones_like(logp))
        rho_tail = torch.where(tail_on, p_tail / m_tail.clamp_min(_EPS), torch.ones_like(m_tail))
        tail_scale = torch.where(tail_on, m_tail / p_tail.clamp_min(_EPS), torch.zeros_like(m_tail))

        rho_c = rho.clamp(tis_low, tis_high)
        c_tail = (rho_tail.clamp(tis_low, tis_high) * tail_scale).clamp(max=_MAX_TAIL_COEF)
        w_center = (mu * rho_c - c_tail.unsqueeze(-1) * pibar) * valid

        rho_k = rho.clamp(max=kl_cap)
        rho_k_tail = rho_tail.clamp(max=kl_cap)
        g_tail = (rho_k_tail * torch.log(rho_k_tail.clamp_min(_EPS)) * tail_scale).clamp(
            -_MAX_TAIL_COEF, _MAX_TAIL_COEF
        )
        w_kl = (mu * rho_k * torch.log(rho_k.clamp_min(_EPS)) - g_tail.unsqueeze(-1) * pibar) * valid

        kl_value = (pibar * (logp - logq)).sum(dim=-1) + torch.where(
            tail_on & (p_tail > _EPS), p_tail * torch.log((p_tail / m_tail.clamp_min(_EPS)).clamp_min(_EPS)), 0.0
        )
        kl_value = torch.where(has_head, kl_value, torch.zeros_like(kl_value))

    center = (w_center * logp).sum(dim=-1)
    kl_surrogate = (w_kl * logp).sum(dim=-1)
    return CenteringTerms(center=center, kl_surrogate=kl_surrogate, kl_value=kl_value, tail_mass=m_tail * has_head)


def gather_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learner log-probs of the sampled tokens [B, T] and of the sampler's top-k tokens [B, T, k], in float32.

    Uses one logsumexp instead of materializing a full [B, T, V] log-softmax.
    """
    logits = logits.float()
    lse = torch.logsumexp(logits, dim=-1)
    logp_labels = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1) - lse
    logp_topk = logits.gather(-1, topk_ids.to(logits.device).long()) - lse.unsqueeze(-1)
    return logp_labels, logp_topk


TOKEN_ID_PREFIX = "token_id:"


def unpack_flat_logprobs(
    flat: Any, sampled_token_ids: Sequence[int], k: int
) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Read vLLM 0.19 FINAL_ONLY rows as sampled log-probabilities and compact [tokens, k] arrays.

    Each native row stores the sampled entry first, followed by the sorted k head entries. The completion API
    keeps the sampled ID first in insertion order (even when it also occurs in the head), clamps at -9999,
    and the JSON parser's stable sort keeps that ID first among ties.
    """
    if k < 1:
        raise ValueError("top-k width must be positive")
    n = len(sampled_token_ids)
    if flat is None:
        if n:
            raise ValueError("vLLM returned sampled tokens without flat logprobs")
        ids, logq = empty_topk_rows(0, k)
        return [], ids, logq
    if not hasattr(flat, "start_indices"):
        raise ValueError("expected vLLM FlatLogprobs from a FINAL_ONLY request")

    width = k + 1
    starts = np.arange(n, dtype=np.int64) * width
    ids = np.asarray(flat.token_ids, dtype=np.int32)
    logq = np.asarray(flat.logprobs, dtype=np.float32)
    if (
        not np.array_equal(flat.start_indices, starts)
        or not np.array_equal(flat.end_indices, starts + width)
        or ids.shape != (n * width,)
        or logq.shape != ids.shape
    ):
        raise ValueError(f"expected {n} contiguous flat logprob rows of width {width}")
    id_rows = ids.reshape(n, width)
    if not np.array_equal(id_rows[:, 0], sampled_token_ids):
        raise ValueError("sampled token IDs disagree with the first entries of vLLM flat logprob rows")
    head_ids = id_rows[:, 1:].copy()
    head_logq = np.maximum(logq.reshape(n, width)[:, 1:], -9999.0)
    sampled = id_rows[:, 0]
    matches = head_ids == sampled[:, None]
    # A duplicate in the API's per-position dict overwrites the sampled entry with its head value.
    old_position = np.where(matches.any(axis=1), matches.argmax(axis=1), -1)
    sampled_offsets = starts + old_position + 1
    sampled_logq = [max(flat.logprobs[i], -9999.0) for i in sampled_offsets]
    first = (head_logq > np.asarray(sampled_logq, dtype=np.float32)[:, None]).sum(axis=1)
    # Ordinary rows already match the API. Only move the sampled ID when a tie changes its order or membership.
    for row in np.flatnonzero((first < k) & (first != old_position)):
        begin = first[row]
        end = old_position[row] if old_position[row] >= 0 else k - 1
        head_ids[row, begin + 1 : end + 1] = head_ids[row, begin:end]
        head_logq[row, begin + 1 : end + 1] = head_logq[row, begin:end]
        head_ids[row, begin] = sampled[row]
        head_logq[row, begin] = sampled_logq[row]
    return sampled_logq, head_ids, head_logq


def parse_top_logprobs(top_logprobs: list[dict[str, float] | None], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert OpenAI-style ``top_logprobs`` (one dict per token, keys ``"token_id:<id>"``) into [n, k] arrays.

    Keeps the k most likely entries per token (vLLM may add the sampled token as an extra entry). Unused slots get
    id 0 and log-prob -inf.

    The rollout actors read vLLM's native flat log-probs with :func:`unpack_flat_logprobs`; this parser of the
    completion-API format is the reference the tests compare that reader against.
    """
    n = len(top_logprobs)
    ids = np.zeros((n, k), dtype=np.int32)
    logq = np.full((n, k), -np.inf, dtype=np.float32)
    for row, entry in enumerate(top_logprobs):
        if not entry:
            continue
        items = sorted(entry.items(), key=lambda kv: kv[1], reverse=True)[:k]
        for col, (key, value) in enumerate(items):
            if not key.startswith(TOKEN_ID_PREFIX):
                raise ValueError(
                    f"expected top_logprobs keys like '{TOKEN_ID_PREFIX}123' (return_tokens_as_token_ids), got {key!r}"
                )
            ids[row, col] = int(key[len(TOKEN_ID_PREFIX) :])
            logq[row, col] = value
    return ids, logq


def empty_topk_rows(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((n, k), dtype=np.int32), np.full((n, k), -np.inf, dtype=np.float32)
