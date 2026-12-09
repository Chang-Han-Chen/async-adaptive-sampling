# Method details for budgeted adaptive sampling

This repo is a fork of the Never Give Up (NGU) codebase (itself a fork of AI2's open-instruct). It adds:

- **Prior-guided retries.** The sampler holds visits based on a pass-rate estimate and trains on a zero-sum
  contrast from the eligible pool once a second success arrives.
- **Score centering (SC) and regularized score centering (RSC)** in the loss, so pooled rollouts from older policy
  versions can be trained on.
- A **compute meter** for every method, so arms are compared at equal compute.

Logic: [`open_instruct/adaptive_v2.py`](open_instruct/adaptive_v2.py) (sampler),
[`open_instruct/score_centering.py`](open_instruct/score_centering.py) (loss terms). Both are pure functions with CPU
tests. Early results and their caveats: [`experiments/as_v2/RESULTS.md`](experiments/as_v2/RESULTS.md). How our
cluster runs were launched: [`experiments/as_v2/RUNBOOK.md`](experiments/as_v2/RUNBOOK.md).

## The sampler in four rules

A **visit** is one group of `n` rollouts for a prompt.

1. **Hold and pool.** After each visit, `p_pos = (s_i + N_i) / (n0_i + M_i)` (prior, for example from a data vendor:
   `s_i` successes in `n0_i` draws; ours so far: `N_i` in `M_i`). The prompt's **live pool** is the new visit plus
   its held visits that were dispatched at most `--as_max_visit_age` (16) policy versions before it.
   - live pool has ≥ 2 successes → train the pool as **one group**; the prompt is **done** for this retry chain
     (a new epoch can draw it again).
   - otherwise `p_pos > cap` → **hold** the visit and **retry** the prompt (back of the queue, ~3 steps later).
   - otherwise → **pause**: held visits are discarded; the prompt comes back only if the cap drops.

   A prompt with one success is never trained on until a second success corroborates it.
   Each training rollout gets a seed derived from the run seed, epoch, prompt index, retry number and rollout index.
   Replaying the same outstanding request after a restart reproduces its seeds.
   `--as_target_successes 1` trains at the first success instead ("NGU with our cap and τ").
2. **Contrast.** A pooled group with `K` successes among `M` rollouts is trained as
   `w · (mean score of successes − mean score of failures)`, `w = K(M−K)/(M−1)`. This is RLOO over the pool.
3. **Subset.** Keep every rollout of the rarer outcome and `m = clamp(round(w/τ), 1, n_common)` of the common one,
   picked uniformly. Coefficients `±w / (count kept on that side)` sum to exactly zero in every group.
4. **Two knobs.** `τ ← √(c·v̄/k̄)` from running averages (`c = 3`). With `--as_cost_per_prompt_target`, the cap follows
   dual ascent on the budget; without it (the first experiments) the cap is fixed.

Compute = generated response tokens + 3 × trained response tokens (`compute/cost`, logged by every arm).

## What is guaranteed

- **Each prompt's gradient direction is exact for the policy that sampled it.** Every decision (hold, pool, retry,
  pause, expire, and which common-outcome rollouts are kept) depends on success counts and timing only, never on the
  content of a rollout. For binary rewards, given the counts, a group's expected contrast is then a positive multiple
  of `∇p_i` when its rollouts come from one policy version, and a positive combination of the per-version terms when
  a pool spans several.
- **Subsampling adds variance, not bias.** The kept common-outcome rollouts are a uniform random subset, so their
  mean score is an unbiased estimate of the full mean for any subset size.
- **Prompt weights are implicit**, not uniform. A prompt's weight is roughly the number of rollouts spent on it:
  the group size on easy prompts and about `2/p` on hard ones (about a `2·log p` objective), and zero for prompts
  that are paused before a second success. Lowering the cap moves weight toward harder prompts.
- **Coefficients sum to zero in every trained group** (`as/max_visit_advantage_sum_abs`).
- **The batch gradient uses a fixed denominator**: `--as_v2` requires a constant `--loss_denominator`
  (`grpo_fast.setup_runtime_variables` validates the learner settings).
- Not guaranteed: an unbiased *update* (Adam, clipping, TIS caps act on the estimate), or the gradient of the
  *current* learner. Without importance weights the expected update is the sampler's policy gradient pushed through
  the learner's network; TIS moves it toward the learner's, up to the cap.

## The loss: TIS + score centering (+ KL)

For a token in a retained rollout, let `A` be its training advantage, `ρ = π_θ/μ` the detached importance ratio,
and `q` the rollout's probability of inclusion in the training subset. The update uses

    A · ( ρ_TIS · ∇log π(a_t) − E_μ[ρ_TIS ∇log π] )  −  (β/q) · ∇KL(π_θ ‖ μ)

- **TIS** (`--truncated_importance_sampling_ratio_cap 2.0`) was already in NGU's recipe; every arm keeps it.
- **SC** (`--score_centering`) subtracts the sampler-expected score at every position, which removes the drift that
  reward baselines cause off-policy. vLLM logs its top-k tokens per position (`--sc_top_k`, default 128); the
  sampler's remaining mass is spread over the tail in proportion to the learner's probabilities, which reduces every
  term to a weighted sum over the top-k tokens. On-policy the term is exactly zero (tested).
- **RSC** (`--rsc_beta 0.01`) adds the reverse-KL pull toward the sampler with a ratio cap of 2.
  In a pooled group, `q` is the fraction kept among rollouts with the same outcome. For example, retaining
  2 of 2 successes and 6 of 14 failures gives KL coefficients of `β` and `(14/6)β` respectively.
  With the fixed denominator, the expected KL gradient over subset selection equals the full trainable pool's
  KL gradient. The reward and centering terms already account for selection through `A`.
- Settings follow arXiv 2611.21791 (β = 0.01, caps 2). For the expectation under the sampler, that paper uses 128
  Monte Carlo draws per position and the original SC paper uses top-128 plus a modeled tail; vLLM cannot return extra
  draws, so we use its top-128 plus the modeled tail. The rollout actor requests flat log-probs directly from its
  vLLM engine during generation. It sends the sampler's token IDs and log-probs to the learner as int32 and float32
  arrays. Without tools or stop strings the request sets `detokenize=False`, because vLLM otherwise decodes each
  of the 129 logged tokens per position to a string. The GSM8K smoke test measures live throughput at k = 128. `sc/sampler_tail_mass` reports the mass left to
  the tail model.
- Requires temperature 1.0, top-p 1.0 and one gradient step per batch (checked at startup).

## Arms

| Arm | Sampler | Loss |
|---|---|---|
| `grpo` | active sampling, no retries | TIS + SC |
| `ngu` | NGU, p = 0.875, pending attempts merged if dispatched within 16 policy versions | TIS + SC + KL |
| `asv2` (Ours, subsampling + retries) | hold to 2 successes, pooled, cap 0.02, τ | TIS + SC + KL |
| `asv2_t1` | as `asv2` but trains at the first success | TIS + SC + KL |
| `grpo_plain` (control) | active sampling | TIS only (NGU's original loss) |
| Ours (subsampling only) | subsamples each mixed visit with `--as_v2 --as_target_successes 1 --as_cap_min 1.0 --as_cap 1.0 --as_cap_max 1.0` | TIS + SC (no `--rsc_beta`) |

The baseline `grpo` has no held visits (its only staleness is the async lag of ≤ 4 steps), so it gets SC without the
KL penalty. As a result the comparison of `grpo` with `ngu` or `asv2` changes the loss as well as the sampler; a
`grpo` run with the KL term (`--rsc_beta 0.01`) is the missing control. The no-retry subsampling control shares the
TIS and score-centering terms with `grpo` and uses our contrast coefficients and fixed loss denominator.
The GSM8K control (`grpo_plain` vs `grpo` vs `grpo_rsc`) checks
that SC and the KL term do not change plain GRPO much.

## What changed relative to NGU

| File | Change |
|---|---|
| `open_instruct/adaptive_v2.py` | **New.** Posterior, decision rule, contrast subset, τ and cap controllers, state. |
| `open_instruct/score_centering.py` | **New.** SC and reverse-KL terms from top-k + modeled tail; top-k parsing. |
| `open_instruct/data_loader.py` | `as_*` options; hold-and-pool branch in `accumulate_inference_batches`; controllers, `as/*` and `compute/*` metrics; checkpointed state; top-k carried through merge / subset / packing; zero-loss padding instead of truncating packs; NGU retry-suffix fix across epochs. |
| `open_instruct/vllm_utils.py` | Collects the sampled-token and top-k log-probs from the actor's vLLM engine with `flat_logprobs=True`. |
| `open_instruct/grpo_fast.py`, `grpo_utils.py` | `--score_centering`, `--sc_top_k`, `--rsc_beta`, `--rsc_kl_cap`; centered loss; startup checks. |
| `open_instruct/test_adaptive_v2.py`, `test_data_loader_as_v2.py`, `test_score_centering.py` | **New.** CPU tests for the sampler, the loss terms, the top-k plumbing and restart replay. |
| `scripts/as_v2/` | **New.** K-draw prior estimation, train / held-out split, W&B comparison at matched compute. |
| `experiments/as_v2/` | **New.** Slurm launchers, setup script, runbook and audit notes for our cluster; early results. |
| `open_instruct/offline_eval_snapshots.py`, `local_metrics.py`, `pass_at_k.py`, `deepscaler_grader/` | **New.** Experiment tooling: frozen-checkpoint evaluation, on-disk metrics, pass@k with unresolved grades, the DeepScaleR math grader. |

## Design notes

- **One trainer, `grpo_fast.py`.** In this fork `grpo.py` (OLMo-core) lacks `Qwen/Qwen3-4B-Base` in its model table and
  turns `--lr_scheduler_type constant` into a linear decay. Baselines are rerun here rather than taken from the paper.
- **Pooling vs per-visit baselines.** With binary rewards any count-based baseline keeps the direction exact, so pooling
  only changes prompt weights (very little: `w ≈ K` either way on hard prompts) and lets failures from all-fail visits
  be used.
- **Group size 16, 8 groups per step** on DeepScaleR, as in NGU's run.
- **Cap 0.02, fixed** in the first experiments; the budget controller is off.
- **Priors.** DeepScaleR-10k ships 32 draws per prompt from Qwen3-4B-Base; GSM8K-harder ships 512 from
  Qwen2.5-0.5B-Instruct. `scripts/as_v2/estimate_prior.py` adds a 128-draw prior to any other dataset.

## Known limitations

- **Evidence so far is thin.** Two training seeds of 400 steps on one benchmark
  ([`experiments/as_v2/RESULTS.md`](experiments/as_v2/RESULTS.md)). The budget controller for the cap has unit tests
  but was not used in those runs.
- **The posterior restarts every epoch.** A prompt's own counts are kept per epoch, so each new pass over the data
  starts again from the prior, however the prompt did in the previous pass.
- **A zero prior ends retries after one visit.** With `s_i = 0`, an all-fail visit leaves `p_pos = 0`, which is below
  any cap, so the prompt is paused. Prompts the prior never saw solved therefore get one visit per epoch unless
  that visit produces a success.
- The SC path computes log-probs from float32 logits (one extra copy of the logits per pack); watch learner memory.
- Rewards must be binary `{0, max score}` (checked). No format or length rewards with `--as_v2`.
- Age is measured between a prompt's own visits (policy versions at dispatch). A rollout's staleness when it is
  trained is that plus the newest visit's async lag, so up to about 20 versions with the default settings.
- A paused prompt from an earlier epoch can be resumed while the same prompt is also fresh in the new epoch.
- Use `grpo_fast.py` for `--as_v2` and `--score_centering`. Its learner requires a fixed loss denominator when subsampling,
  one epoch and one minibatch per rollout batch; a loaded reference policy requires `--beta 0`.
- The cost meter counts generated response tokens plus three times trained response tokens. It excludes prompt
  prefill, evaluation, padding, top-k logging overhead and GPU idle time. Report elapsed time and GPU-hours with it.
- Held visits (with their top-k arrays) are part of the sampler state, so checkpoints of our retry runs and NGU runs are
  larger than before.
- The per-token zero sum is not exact when failures and successes differ in length
  (`as/token_weighted_advantage_sum`).
