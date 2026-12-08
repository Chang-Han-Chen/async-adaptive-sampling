"""CPU tests for open_instruct/score_centering.py against brute-force full-vocabulary formulas."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from open_instruct import score_centering as sc

V, K = 50, 8


def test_unpack_flat_logprobs_matches_completion_api():
    # First entry is the sampled token. The remaining entries are the kernel's sorted head.
    rows = [
        ([4, 4, 7, 8], [-0.5, -0.5, -1.0, -3.0]),  # sample in head
        ([9, 4, 7, 8], [-4.0, -0.5, -1.0, -3.0]),  # sample outside head
        ([8, 4, 7, 8], [-1.0, -0.5, -1.0, -1.0]),  # sample moves ahead of a tied head token
        ([9, 4, 7, 8], [-1.0, -0.5, -1.0, -1.0]),  # sample outside head wins a tie at cutoff
        ([9, 4, 7, 8], [-np.inf, -0.5, -10000.0, -np.inf]),  # HTTP clamp creates a tie
        ([9, 4, 7, 8], [-np.inf, -np.inf, -np.inf, -np.inf]),
    ]
    sampled_ids = [ids[0] for ids, _ in rows]
    flat = SimpleNamespace(
        start_indices=list(range(0, 4 * len(rows), 4)),
        end_indices=list(range(4, 4 * len(rows) + 1, 4)),
        token_ids=[token for ids, _ in rows for token in ids],
        logprobs=[value for _, logq in rows for value in logq],
    )
    # vLLM's Completion API uses an insertion-ordered dict and floors every logprob at -9999.
    api_rows = [
        {f"token_id:{token}": max(value, -9999.0) for token, value in zip(ids, logq, strict=True)}
        for ids, logq in rows
    ]
    expected_ids, expected_logq = sc.parse_top_logprobs(api_rows, k=3)
    actual_sampled, actual_ids, actual_logq = sc.unpack_flat_logprobs(flat, sampled_ids, k=3)
    assert actual_sampled == [row[f"token_id:{token}"] for token, row in zip(sampled_ids, api_rows, strict=True)]
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_array_equal(actual_logq, expected_logq)
    assert actual_ids.dtype == np.int32 and actual_ids.flags.c_contiguous
    assert actual_logq.dtype == np.float32 and actual_logq.flags.c_contiguous


@pytest.mark.parametrize("flat", [None, SimpleNamespace(start_indices=[], end_indices=[], token_ids=[], logprobs=[])])
def test_unpack_flat_logprobs_empty_completion(flat):
    sampled, ids, logq = sc.unpack_flat_logprobs(flat, [], k=7)
    assert sampled == []
    assert ids.shape == logq.shape == (0, 7)
    assert ids.dtype == np.int32 and logq.dtype == np.float32


@pytest.mark.parametrize(
    "fields, sampled_ids",
    [
        ({"start_indices": [1]}, [9]),
        ({"end_indices": [2]}, [9]),
        ({"token_ids": [9, 1]}, [9]),
        ({"logprobs": [-1.0, -2.0]}, [9]),
        ({}, [1]),
    ],
)
def test_unpack_flat_logprobs_rejects_misaligned_rows(fields, sampled_ids):
    flat = {"start_indices": [0], "end_indices": [3], "token_ids": [9, 1, 2], "logprobs": [-3.0, -1.0, -2.0]}
    with pytest.raises(ValueError):
        sc.unpack_flat_logprobs(SimpleNamespace(**(flat | fields)), sampled_ids, k=2)


def _setup(seed: int, shift: float, full_head: bool = False):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(2, 3, V, generator=g, dtype=torch.float64, requires_grad=True)  # learner logits
    z_mu = (z.detach() + shift * torch.randn(2, 3, V, generator=g, dtype=torch.float64)).clone()
    mu_full = torch.softmax(z_mu, -1)
    k = V if full_head else K
    logq_topk, ids = torch.log(mu_full).topk(k, dim=-1)
    return z, mu_full, ids, logq_topk


def _modeled_sampler(z, mu_full, ids):
    """The distribution the implementation assumes: exact head, tail mass spread in proportion to the learner."""
    pi = torch.softmax(z.detach(), -1)
    head = torch.zeros_like(pi, dtype=torch.bool).scatter_(-1, ids, True)
    m_tail = 1.0 - (mu_full * head).sum(-1, keepdim=True)
    p_tail = 1.0 - (pi * head).sum(-1, keepdim=True)
    return torch.where(head, mu_full, m_tail * pi / p_tail), pi


def _grad(scalar, z):
    (g,) = torch.autograd.grad(scalar, z, retain_graph=True)
    return g


@pytest.mark.parametrize("lo,hi", [(1.0, 1.0), (0.0, 2.0), (0.0, 1e9)])
def test_centering_gradient_matches_brute_force(lo, hi):
    z, mu_full, ids, logq_topk = _setup(0, shift=0.7)
    _, logp_topk = sc.gather_logprobs(z, ids[..., 0], ids)
    terms = sc.centering_terms(logp_topk.double(), logq_topk, tis_low=lo, tis_high=hi, kl_cap=2.0)
    mu_model, pi = _modeled_sampler(z, mu_full, ids)
    rho = (pi / mu_model).clamp(lo, hi)
    brute = (mu_model * rho * torch.log_softmax(z, -1)).sum()
    assert torch.allclose(_grad(terms.center.sum(), z), _grad(brute, z), atol=1e-5)


def test_full_importance_sampling_needs_no_centering():
    z, _, ids, logq_topk = _setup(1, shift=0.5)
    _, logp_topk = sc.gather_logprobs(z, ids[..., 0], ids)
    terms = sc.centering_terms(logp_topk.double(), logq_topk, tis_low=0.0, tis_high=1e9)
    assert _grad(terms.center.sum(), z).abs().max() < 1e-5


def test_on_policy_is_a_no_op():
    z, _, ids, _ = _setup(2, shift=0.0)
    logp_labels, logp_topk = sc.gather_logprobs(z, ids[..., 0], ids)
    terms = sc.centering_terms(logp_topk, logp_topk.detach(), tis_low=0.0, tis_high=2.0)
    assert _grad(terms.center.sum(), z).abs().max() < 1e-5
    assert _grad(terms.kl_surrogate.sum(), z).abs().max() < 1e-5
    assert terms.kl_value.abs().max() < 1e-5
    assert torch.allclose(
        logp_labels.double(), torch.log_softmax(z, -1).gather(-1, ids[..., :1]).squeeze(-1), atol=1e-5
    )


@pytest.mark.parametrize("full_head", [True, False])
def test_kl_surrogate_gradient_is_reverse_kl_gradient(full_head):
    z, mu_full, ids, logq_topk = _setup(3, shift=0.4, full_head=full_head)
    _, logp_topk = sc.gather_logprobs(z, ids[..., 0], ids)
    terms = sc.centering_terms(logp_topk.double(), logq_topk, kl_cap=1e9)
    mu_model, _ = _modeled_sampler(z, mu_full, ids)
    pi = torch.softmax(z, -1)
    kl = (pi * (torch.log(pi) - torch.log(mu_model))).sum()
    assert torch.allclose(_grad(terms.kl_surrogate.sum(), z), _grad(kl, z), atol=1e-4)
    assert torch.allclose(terms.kl_value.sum().double(), kl.detach(), atol=1e-3)


def test_positions_without_topk_contribute_nothing():
    z, _, ids, logq_topk = _setup(4, shift=0.5)
    logq_topk = logq_topk.clone()
    logq_topk[0, 1] = float("-inf")  # e.g. a prompt token
    _, logp_topk = sc.gather_logprobs(z, ids[..., 0], ids)
    terms = sc.centering_terms(logp_topk.double(), logq_topk)
    assert terms.center[0, 1] == 0 and terms.kl_surrogate[0, 1] == 0 and terms.tail_mass[0, 1] == 0
    assert torch.isfinite(terms.center).all() and torch.isfinite(terms.kl_surrogate).all()


def test_centered_update_is_invariant_to_a_constant_reward_shift():
    """E_mu[ rho*psi(a) - E_mu[rho psi] ] = 0 exactly, so a constant added to every advantage adds no drift."""
    z, mu_full, ids, logq_topk = _setup(5, shift=0.8, full_head=True)
    logp_all = torch.log_softmax(z, -1)
    _, logp_topk = sc.gather_logprobs(z, ids[..., 0], ids)
    terms = sc.centering_terms(logp_topk.double(), logq_topk, tis_low=0.0, tis_high=2.0)
    rho = (torch.softmax(z.detach(), -1) / mu_full).clamp(0.0, 2.0)
    expected_sampled_term = (mu_full * rho * logp_all).sum()  # E_mu over the sampled token of rho * log pi
    drift = _grad(expected_sampled_term - terms.center.sum(), z)
    assert drift.abs().max() < 1e-5
    uncentered = _grad(expected_sampled_term, z)
    assert uncentered.abs().max() > 1e-3  # without centering there is a drift


def test_forward_for_logprobs_returns_topk_logprobs():
    from open_instruct import grpo_utils  # noqa: PLC0415 -- only this test needs the trainer dependencies

    vocab, seq = 12, 6
    g = torch.Generator().manual_seed(0)
    table = torch.randn(vocab, vocab, generator=g, requires_grad=True)

    def model(input_ids, attention_mask=None, position_ids=None):
        return table[input_ids]  # logits [B, T, V]

    tokens = torch.randint(1, vocab, (1, seq), generator=g)
    topk_ids = torch.randint(0, vocab, (1, seq, 3), generator=g)
    position_ids = torch.arange(seq).unsqueeze(0)
    logp, entropy, logp_topk = grpo_utils.forward_for_logprobs(
        model, tokens, None, position_ids, pad_token_id=0, temperature=1.0, topk_ids=topk_ids[:, 1:], return_topk=True
    )
    full = torch.log_softmax(table[tokens][:, :-1], -1)
    assert torch.allclose(logp, full.gather(-1, tokens[:, 1:].unsqueeze(-1)).squeeze(-1), atol=1e-5)
    assert torch.allclose(logp_topk, full.gather(-1, topk_ids[:, 1:]), atol=1e-5)
    assert logp_topk.requires_grad and entropy is None
    # the default call keeps its two-value contract
    assert len(grpo_utils.forward_for_logprobs(model, tokens, None, position_ids, 0, 1.0)) == 2
