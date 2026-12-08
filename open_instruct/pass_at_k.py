"""Pass@k estimates for evaluation prompts with resolved or ungradable completions."""

import math

import numpy as np


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Estimate pass@k for one prompt."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if not (0 <= num_correct <= num_samples):
        raise ValueError(
            f"num_correct must satisfy 0 <= num_correct <= num_samples, got {num_correct} with {num_samples}."
        )
    if not (1 <= k <= num_samples):
        raise ValueError(f"k must satisfy 1 <= k <= num_samples, got {k} with {num_samples}.")
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - (math.comb(num_samples - num_correct, k) / math.comb(num_samples, k))


def compute_pass_at_k_metrics(
    correct_per_prompt: np.ndarray, known_per_prompt: np.ndarray | None = None, prefix: str = "eval"
) -> dict[str, float]:
    """Estimate prompt-averaged pass@k from resolved draws and report the eligible prompt count."""
    correct = np.asarray(correct_per_prompt, dtype=bool)
    if correct.ndim != 2 or not correct.size:
        return {}
    known = np.ones_like(correct) if known_per_prompt is None else np.asarray(known_per_prompt, dtype=bool)
    if known.shape != correct.shape:
        raise ValueError("eval correctness and resolved-outcome masks must have the same shape")
    totals = known.sum(axis=1)
    successes = (correct & known).sum(axis=1)
    n = correct.shape[1]
    metrics = {
        f"{prefix}/graded_draws": int(totals.sum()),
        f"{prefix}/unresolved_draws": int(known.size - totals.sum()),
    }
    ks = sorted({n, *(2**i for i in range(n.bit_length()))})
    for k in ks:
        estimates = [
            estimate_pass_at_k(int(total), int(passed), k) for total, passed in zip(totals, successes) if total >= k
        ]
        metrics[f"{prefix}/pass_at_{k}_eligible_prompts"] = len(estimates)
        if estimates:
            rate = float(np.mean(estimates))
            metrics[f"{prefix}/pass_at_{k}"] = rate
            if prefix == "eval" and k & (k - 1) == 0:
                metrics[f"{prefix}/pass_at_{k}_unbiased"] = rate
    return metrics
