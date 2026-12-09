# Never Give Up, but pause wisely:

*Unbiased Rollout Subsampling and Prior-Guided Retries under a Total Compute Budget*

In reinforcement learning with verifiable rewards, we spend compute both generating answers and training on them. We ask when to spend more on a difficult prompt and when to save compute by training on fewer of its answers. Our method keeps every rollout with the rarer outcome, samples and reweights the rest, and uses a pass-rate estimate to decide whether another visit to a prompt is worth the generation budget.

In Seed 2, **Ours (subsampling only)** averaged **2.17 percentage points above GRPO** on held-out DeepScaleR pass@1 across their shared range of estimated compute budgets. The paired 95% interval was [+0.98, +3.38] points. At the largest shared budget, the difference was +0.27 points [−2.32, +2.93]. At step 400, subsampling used **41.5% less estimated compute** and scored **41.45% versus 43.41%** for GRPO.

![Seed 2 held-out DeepScaleR pass@1 versus estimated compute for GRPO, NGU and our two variants](experiments/as_v2/seed2-pass-at-1.png)

*Frozen checkpoints every 50 updates on 128 hard DeepScaleR prompts with 32 draws each. Each curve comes from one training seed. Markers show observed checkpoints at their own compute costs. Lines connect the markers. The figure omits uncertainty intervals. The matched-compute analysis interpolates between checkpoints. [See the paired comparisons](experiments/as_v2/RESULTS.md#paired-comparisons-seed-2).*

## The problem

GRPO-style training samples a group of rollouts per prompt, grades them pass or fail, and trains on the
rollouts from groups containing both outcomes. This creates two opportunities to allocate compute.

**Training on a subset.** A group with 2 successes and 14 failures trains on the contrast between the two
outcomes. A representative sample of the failures can estimate their mean while sending fewer rollouts to
the learner.

**Retrying selectively.** An all-fail group has no within-prompt reward contrast. GRPO discards it and moves on.
NGU showed that retrying such prompts and merging attempts can help on hard problems. Its probabilistic
retry rule gives all-fail groups the same chance of another visit. A prompt with a promising pass-rate estimate
and a prompt with an incorrect answer key can therefore both draw more generation compute. This choice matters
when prompts are scarce or generation is expensive.

## The method

### 1. Train on a subset, without bias

For binary rewards, the leave-one-out contribution of a group with `K` successes among `M` rollouts is a
contrast between mean policy scores (gradients of rollout log probability).

```
w × (mean score of the successes − mean score of the failures),    w = K (M − K) / (M − 1)
```

Each side is an average, and the average of a uniformly random subset is an unbiased estimate of the full average.
We keep **every rollout of the rarer outcome** and draw `round(w / τ)` rollouts of the common outcome
uniformly without replacement. We clamp the count between one and the number available and assign
coefficients `±w / (number kept on that side)`.

| A group with 2 successes and 14 failures (τ = 0.3) | Full group | Subset |
|---|---:|---:|
| Rollouts trained | 16 | 8 |
| Coefficient of each success | +0.93 | +0.93 |
| Coefficient of each trained failure | −0.13 | −0.31 |
| Sum of coefficients | 0 | 0 |

The subset sends 8 of 16 rollouts to the learner. The parameter τ controls the subset size, and a controller
updates it during training to balance variance against estimated compute.

### 2. Retry with a prior, and wait for a second success

Each prompt starts with a prior of `s` successes in `n₀` draws. After every visit, the prompt's own results
update its pass-rate estimate, `p = (s + successes so far) / (n₀ + rollouts so far)`.

```mermaid
flowchart TD
    visit["Sample a visit and update the pass-rate estimate"] --> pool{"Two successes in the live pool?"}
    pool -->|Yes| train["Subsample the pool and train if it contains both outcomes"]
    pool -->|No| estimate{"Pass-rate estimate above the cap?"}
    estimate -->|Yes| hold["Hold the visit and requeue the prompt"]
    hold --> visit
    estimate -->|No| pause["Pause the prompt and discard held rollouts"]
```

- **Hold and pool.** Hold recent visits until the live pool reaches two successes. Expire visits outside the age
  limit, then train on a subset of the eligible pool if it contains both outcomes.
- **Pause.** Below the success target, a prompt whose pass-rate estimate is at or below the cap is paused, and its
  held rollouts are discarded. A lower cap can make it eligible again.

### 3. A loss for stale rollouts

Pooled rollouts can be several policy versions old. The loss therefore adds score centering, and optionally a
reverse-KL term, to NGU's truncated importance sampling. Both are computed from the sampler's top-128
log-probabilities, which the rollout engine records.

### What is guaranteed

- **Unbiased subset estimate.** For a fixed mixed-outcome pool and loss denominator, the expected subsampled
  reward-gradient contribution equals the full pool's contribution.
- **Zero-sum rollout coefficients.** The positive and negative coefficients cancel within each trained group.
- **Prompt weights depend on sampling.** Holding, retrying, and pausing affect how frequently prompts contribute and
  how much weight they receive. Pools can span several sampling policies, and stale-rollout corrections and Adam
  affect the final update.

[`AS_V2.md`](AS_V2.md) has the full statement, the controllers and the known limitations.

The retry variant uses a fixed cap of 0.02 in the reported runs. The subsampling-only variant disables retries.
Both variants use `--as_v2` in the code.

## Results

We trained Qwen3-4B-Base on 9,753 audited DeepScaleR prompts for 400 learner updates per run. Our compute proxy is **generated response tokens + 3 × trained response tokens**. It excludes the cost of obtaining prompt priors, evaluation, and GPU idle time. The table compares final checkpoints at their respective budgets. DeepScaleR pass@1 averages success rates across the held-out prompts. The AIME column counts problems solved at least once in 32 draws.

| Seed 2 arm | Estimated compute (M token-equivalents) | Hard DeepScaleR pass@1 | AIME 2025 solved |
|---|---:|---:|---:|
| GRPO | 559.0 | 43.41% | 13/30 |
| NGU | 619.4 | 40.97% | 18/30 |
| Ours (subsampling only) | 326.9 | 41.45% | 13/30 |
| Ours (subsampling + retries) | 525.4 | 40.75% | 10/30 |

The retry variant averaged **3.37 points above NGU** in hard DeepScaleR pass@1 across their shared estimated-compute range (paired 95% interval [+2.03, +4.73]). At step 400 it finished **2.7 points below GRPO**. The paired intervals measure variation across prompts within Seed 2. We ran the subsampling-only control in that seed alone.

The subsampling-only run consumed 4,906 distinct prompts in its first pass. The original NGU study used longer runs. Repeated exposures to a fixed pool give us a setting in which to test whether retrying a prompt makes better use of the generation budget. Our retry arm also uses a KL term, so the current two variants do not isolate the effect of retries. [Full results, evaluation setup, and limitations](experiments/as_v2/RESULTS.md) · [NGU experimental setup](https://arxiv.org/html/2609.13443v1)

## What success looks like

| Question | Test |
|---|---|
| Can subsampling save compute while preserving accuracy? | Repeat across at least three seeds with a prespecified acceptable pass@1 drop at matched compute. A proposed compute target is a 30% reduction at a fixed number of updates. |
| Do retries pay when prompts are scarce? | Compare the two variants with the same loss and total compute budget over repeated passes through a fixed pool. A 1,000-prompt pool is a proposed test setting. Compare both pass@1 and pass@32 on hard held-out questions. |
| Does the prior direct retries to productive prompts? | Compare prior-guided and fixed-probability retries at the same budget, including the cost of estimating the prior. Measure how much generation goes to low-success prompts and whether gating preserves held-out accuracy and coverage. |

The current posterior resets each pass. With the unsmoothed estimator, a zero prior followed by an all-fail
visit yields a zero pass-rate estimate and pauses the prompt. The adaptive cap controller has unit-test
coverage. The reported retry runs use a fixed cap.

## Getting started

For CPU-only checks, use a Python 3.12 environment with NumPy, PyTorch, and pytest. Run the checks from the repository root.

```bash
python -m pytest open_instruct/test_adaptive_v2.py open_instruct/test_score_centering.py \
    -k 'not test_forward_for_logprobs_returns_topk_logprobs'
```

On a CUDA-enabled Slurm cluster, set `AS_ROOT` to a writable path shared by the login and GPU nodes. Set `AS_PARTITION` and `AS_QOS` if your scheduler requires them. Setup prepares the data and uses a GPU to verify the environment and generate missing priors. The smoke test uses two GPUs, and the DeepScaleR example uses four.

```bash
export AS_ROOT=/path/to/shared/as-v2-runs
bash experiments/as_v2/setup_slurm.sh
source experiments/as_v2/common.sh
sbatch $(as_slurm_flags 2) -J smoke_asv2 experiments/as_v2/smoke_gsm8k.sbatch asv2
# After verifying the smoke test
sbatch $(as_slurm_flags 4) -J ds_asv2 experiments/as_v2/deepscaler.sbatch asv2
```

For subsampling without retries, set `--as_target_successes 1 --as_cap_min 1.0 --as_cap 1.0 --as_cap_max 1.0` and `--rsc_beta 0.0`. Both variants use `--score_centering --sc_top_k 128`. Use a distinct `AS_TAG` for each configuration. The [Slurm runbook](experiments/as_v2/RUNBOOK.md) covers configuration, checkpoint resume, and the frozen evaluation used for the reported results.

A custom training set supplies the prior counts in `pass_count` and `num_samples`. To build priors, use the
[prior estimation script](scripts/as_v2/estimate_prior.py).

## Repository layout

| Path | Contents |
|---|---|
| [`AS_V2.md`](AS_V2.md) | Design note: the rules, the guarantees, the controllers, the limitations. |
| [`open_instruct/adaptive_v2.py`](open_instruct/adaptive_v2.py) | The sampler: posterior, decision rule, contrast subset, controllers, checkpointed state. |
| [`open_instruct/score_centering.py`](open_instruct/score_centering.py) | Score centering and the reverse-KL term from the sampler's top-k log-probabilities. |
| `open_instruct/data_loader.py`, `grpo_fast.py` | Integration into the asynchronous trainer: `handle_as_v2_visit`, the loss (search for `use_sc`), the `as_*` options. |
| [`experiments/as_v2/`](experiments/as_v2) | Slurm launchers, the runbook, audit notes and [results](experiments/as_v2/RESULTS.md). |
| [`scripts/as_v2/`](scripts/as_v2) | Prior estimation, train and held-out splits, comparison at matched compute, the DeepScaleR reference audit. |
| `open_instruct/deepscaler_grader/` | The math grader used for rewards. Its `as_vm/vendor/` directory is third-party code with its own license and provenance file. |
| `open_instruct/offline_eval_snapshots.py`, `local_metrics.py`, `pass_at_k.py` | Frozen-checkpoint evaluation, on-disk metrics, pass@k with ungradable draws. |

## Feedback

This is early work and we would value outside views, especially on these questions:

- Is "generated tokens + 3 × trained tokens" a fair yardstick, and how do you account for compute in practice?
- Do you train for several passes over a fixed prompt pool with a pass-rate estimate for each prompt?
- Would you train on a prompt after one success, or wait for a second?
- What would you want to see before trusting a subsampled or pooled gradient in a production stack?

Please open an issue or get in touch.

## Related work and acknowledgements

- **Never Give Up** revisits all-fail prompts and pools attempts after a success. This implementation builds on the authors’ code, which extends AI2’s Open Instruct. [Paper](https://arxiv.org/abs/2609.13443) · [Upstream README and citation](NGU_README.md) · [Open Instruct](https://github.com/allenai/open-instruct)
- **Policy Optimization with Down-Sampling (PODS)** separates rollout generation from updates and studies which rollouts to retain for training. [Paper](https://arxiv.org/abs/2504.13818)
- **Prompt Curriculum Learning** uses a learned value model to select intermediate-difficulty prompts. [Paper](https://arxiv.org/abs/2510.01135)
- **Score centering** corrects drift in off-policy gradients. We use it alongside truncated importance sampling and use the regularized variant in the retry arm. [Score Centering](https://arxiv.org/abs/2609.20807) · [Regularized Score Centering](https://arxiv.org/abs/2611.21791)

Released under the upstream [Apache-2.0 license](LICENSE).
