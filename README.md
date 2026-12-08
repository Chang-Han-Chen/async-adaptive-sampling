# Never Give Up, but pause wisely:

*Unbiased Rollout Subsampling and Prior-Guided Retries under a Total Compute Budget*

> **Status: research code with early results. Feedback is welcome.**
> This is a fork of [Never Give Up](https://github.com/mnoukhov/never-give-up) (NGU), which is itself a fork of
> AI2's [open-instruct](https://github.com/allenai/open-instruct). The upstream NGU README is kept unchanged
> [further down](#learning-to-solve-hard-problems-in-rl-for-llms-by-never-giving-up).

Our method, **AS-v2**, is a sampling rule for RL fine-tuning of language models on pass/fail rewards. It decides
which prompts to sample again and which rollouts to train on under a budget that counts both generation and training.
It has three parts:

1. **An unbiased training subset.** For binary rewards, a group's leave-one-out gradient is a contrast: the mean
   score of the successes minus the mean score of the failures. AS-v2 trains every rollout of the rarer outcome and
   a uniformly random subset of the common one, with coefficients that keep the estimate unbiased and sum to zero
   in every group. Our training-compute proxy counts a trained response token at three times the cost of a
   generated one.
2. **Prior-guided retries (hold and pool).** Each prompt carries a pass-rate prior, for example from a data vendor.
   A prompt that has not yet produced two successes is sampled again while its posterior pass rate stays above a
   cap, and its rollouts are held until the second success arrives. The pooled rollouts are then trained as one
   group. A single lucky success is never trained on by itself.
3. **A loss for stale rollouts.** Pooled rollouts can come from older policy versions, so the loss adds score
   centering (and optionally a reverse-KL term) to NGU's truncated importance sampling.

Every method in this repo also logs the same compute meter (generated response tokens plus three times trained
response tokens), so arms can be compared at equal compute.

## Early results

In Seed 2, no-retry subsampling averaged **2.17 percentage points above GRPO** on held-out DeepScaleR pass@1
across their shared range of estimated compute budgets (paired 95% interval [+0.98, +3.38]). At the largest
shared budget, the difference was +0.27 points [−2.32, +2.93]. At step 400, subsampling used **41.5% less
estimated training compute** and scored 41.45% versus GRPO's 43.41%.

In the same seed, full AS-v2 averaged 3.37 points above NGU across their shared compute range and finished
2.7 points below GRPO at step 400. On AIME 2025, the final checkpoints solved 13 of 30 problems each for
no-retry subsampling and GRPO, 10 for full AS-v2, and 18 for NGU, with 32 draws per problem.

These 400-step experiments show the promise of training on fewer rollouts. The no-retry control had consumed
about half of its first pass. Longer runs with repeated exposure to the same prompts are the next test of
prior-guided retries. [See the results and paired intervals](experiments/as_v2/RESULTS.md).

## Where to look

| If you have | Read |
|---|---|
| 5 minutes | [`AS_V2.md`](AS_V2.md): the rules, what is guaranteed, and the known limitations |
| 15 minutes | [`open_instruct/adaptive_v2.py`](open_instruct/adaptive_v2.py) (the sampler, about 350 lines of pure functions) and [`open_instruct/score_centering.py`](open_instruct/score_centering.py) (the loss terms, about 200 lines) |
| 30 minutes | The integration: `handle_as_v2_visit` in [`open_instruct/data_loader.py`](open_instruct/data_loader.py), and the loss in [`open_instruct/grpo_fast.py`](open_instruct/grpo_fast.py) (search for `use_sc`) |
| An interest in the numbers | [`experiments/as_v2/RESULTS.md`](experiments/as_v2/RESULTS.md) |

The sampler and loss unit tests can run on a laptop with Python 3.12 and `numpy`, `torch`, and `pytest`.

```bash
python -m pytest open_instruct/test_adaptive_v2.py open_instruct/test_score_centering.py \
    -k 'not test_forward_for_logprobs_returns_topk_logprobs'
```

The excluded top-k trainer test and the data-loader integration tests in
`open_instruct/test_data_loader_as_v2.py` use the full Linux environment (`uv sync`).

## Status

- **Tested.** Unit tests cover the subset's unbiasedness and zero sum (by enumerating every subset for small
  groups), the decision rule, both controllers, the loss terms against brute-force gradients, and restart replay.
- **Open experiments.** Longer runs with repeated passes, the adaptive cap controller in training, and rewards
  beyond binary outcomes.

## Feedback we would value

- Is "generated tokens + 3 × trained tokens" a fair yardstick, and how do you account for compute in practice?
- Does the setting match yours: a fixed pool of prompts that cost money, used for several epochs, with a
  pass-rate estimate per prompt?
- Would you train on a prompt after one success, or wait for a second as AS-v2 does?
- What would you want to see before trusting a subsampled or pooled gradient in a production stack?

## Repository map (what this fork adds)

| Path | What |
|---|---|
| `AS_V2.md` | Design note for the method. |
| `open_instruct/adaptive_v2.py`, `test_adaptive_v2.py` | The sampler: posterior, decision rule, contrast subset, the two controllers, checkpointed state. |
| `open_instruct/score_centering.py`, `test_score_centering.py` | Score centering and the reverse-KL term from the sampler's top-k log-probabilities. |
| `open_instruct/data_loader.py`, `grpo_fast.py`, `grpo_utils.py`, `vllm_utils.py` | Integration into NGU's asynchronous trainer: `as_*` options, hold-and-pool, the loss, top-k logging. |
| `experiments/as_v2/` | Slurm recipes, the configurable setup guide, and audit notes. Set storage and scheduler options in the environment before sourcing `common.sh`. |
| `scripts/as_v2/` | Prior estimation by sampling, train / held-out split, comparison at matched compute, and the DeepScaleR reference audit. |
| `open_instruct/deepscaler_grader/` | The math grader used for DeepScaleR rewards. Its `as_vm/vendor/` directory is third-party code with its own license and provenance file. |
| `open_instruct/offline_eval_snapshots.py`, `local_metrics.py`, `pass_at_k.py` | Experiment tooling: frozen-checkpoint evaluation, on-disk metrics, pass@k with unresolved grades. |

The code is released under the upstream Apache-2.0 [`LICENSE`](LICENSE).

---

# Learning to Solve Hard Problems in RL for LLMs by Never Giving Up

Research code for our paper **Learning to Solve Hard Problems in RL for LLMs by Never Giving Up**. In order to do better async RL, we reallocate more compute to harder prompts. Instead of discarding prompts that get all completions incorrect, the trainer requeues them for another attempt with probability `ngu`. If a later attempt finds a correct response, all completions are merged one GRPO group for training.

This is the code for reproducing the experiments in the paper. For cleaner code implementing NGU as an algorithm, check out the [PR in open-instruct](https://github.com/allenai/open-instruct/pull/1861).

See also [the paper on Arxiv](https://arxiv.org/abs/2609.13443) and [the blog post](https://mnoukhov.github.io/posts/ngu/). To cite:

```
@misc{noukhovitch_ngu_2026,
	title = {Learning to Solve Hard Problems in RL for LLMs by Never Giving Up},
	url = {https://arxiv.org/abs/2609.13443},
	author = {Noukhovitch, Michael and Ivison, Hamish and Lambert, Nathan and Courville, Aaron},
	month = sep,
	year = {2026},
}
```

## Info

This is a fork of [`allenai/open-instruct`](https://github.com/allenai/open-instruct)
(forked at commit `3d761d0`). It adds the training-loop changes, three experiment
launch scripts, and the dataset-construction scripts used in the paper.

- Upstream docs (install, Docker, `mason.py`, SFT/DPO/RLVR, evaluation) still
  apply and are preserved verbatim in **[`OPENINSTRUCT_README.md`](OPENINSTRUCT_README.md)**.
- Per-experiment models, datasets, and hyperparameters are in
  **[`experiments/README.md`](experiments/README.md)**.
- This file covers what is specific to the fork and how the never-give-up
  plumbing works.

## Repository layout

| Path | What |
|---|---|
| `experiments/gsm8k/`, `experiments/deepscaler/`, `experiments/manufactoria/` | One training launch script per paper experiment. |
| `experiments/README.md` | Reproduction guide: base model, train/eval datasets, notable flags per experiment. |
| `scripts/data/rlvr/` | Dataset construction: pass@k rollout generation and pass-rate quartile / bucket datasets, plus their Beaker wrappers. |
| `open_instruct/grpo_fast.py` | Async GRPO training entrypoint (learners + vLLM inference actors + data-prep actor + weight-sync thread). |
| `open_instruct/data_loader.py` | `StreamingDataLoader`, `DataPreparationActor`, `accumulate_inference_batches` — async rollout collection, zero-std filtering, never-give-up retries, active/sync sampling. |
| `open_instruct/data_loader_utils.py` | `compute_grouped_advantages` — centered normalization and never-give-up baseline-count rescaling. |
| `open_instruct/code_utils/manufactoria_api.py`, `manufactoria_parser.py` | Manufactoria puzzle simulator served as an HTTP reward API, and the solution parser. |

All training uses `open_instruct/grpo_fast.py`. The GRPO/data-loader options
below live on `StreamingDataLoaderConfig` / `DataLoaderConfig` in
`open_instruct/data_loader.py`.

## Setup

Same as upstream — see [`OPENINSTRUCT_README.md`](OPENINSTRUCT_README.md):

```bash
uv sync
```

## Running the experiments

Each script in `experiments/<name>/` is a thin wrapper that schedules a Beaker job
with `mason.py` and then runs `grpo_fast.py` inside it:

```bash
bash experiments/gsm8k/qwen2.5_0.5b_gsm8k.sh
```

- The Beaker fields are placeholders. Set them per run:
  `BEAKER_IMAGE=you/open_instruct WORKSPACE=... CLUSTER=... BUDGET=... bash experiments/gsm8k/qwen2.5_0.5b_gsm8k.sh`
- **Without Beaker:** delete the `uv run mason.py ... --` prefix and run the
  `uv run open_instruct/grpo_fast.py ...` body under your own launcher
  (`accelerate`/`torchrun`), keeping the flags unchanged.
- Extra CLI args are forwarded to `grpo_fast.py` (`"$@"`), which is how the paper
  sweeps were run.

See [`experiments/README.md`](experiments/README.md) for datasets and full
hyperparameters, and `scripts/data/rlvr/` for how the pass-rate datasets were
built.

## How the async never-give-up plumbing works

### 1. The async pipeline

`grpo_fast.py` runs, connected by Ray queues:

- **learners** (DeepSpeed), which consume one packed batch per training step;
- a pool of **vLLM inference actors** (`LLMRayActor`) that generate completions;
- a single **`DataPreparationActor`** with a background thread that turns finished
  generations into training batches;
- a **`weight_sync_thread`** that pushes updated policy weights to the inference
  actors.

Two queues carry the traffic: `prompt_Q` (prompts → inference) and
`inference_results_Q` (per-prompt `GenerationResult`s → data prep).

The data-prep thread prefills `async_steps × global_batch_size` prompts, then for
each step calls **`accumulate_inference_batches`**, which pulls `GenerationResult`s
off `inference_results_Q` until it has enough *accepted* prompt groups for one
batch, tokenizes/packs them, computes grouped advantages, and exposes them via
`get_data(step)` to the `StreamingDataLoader` on each learner.

- The thread stays up to `async_steps` ahead of the last consumed step, so
  training is off-policy by up to `async_steps` weight versions.
  `--async_steps 1` is the minimal setting.
- `--inflight_updates` lets a weight sync happen without first draining in-flight
  generations.
- `--sync_sampling` forces `async_steps == 1` and, instead of continuously
  replenishing `prompt_Q`, enqueues exactly one fresh batch of prompts per step —
  a deterministic per-step prompt set, close to on-policy.

### 2. Zero-std filtering

`--filter_zero_std_samples` (**on by default**; required by `--active_sampling`):
if all `num_samples_per_prompt_rollout` completions for a prompt get the same
reward (reward std 0 — the prompt is fully solved or fully failed), the group
gives GRPO no gradient signal and is dropped from the batch.

`--active_sampling`: keep pulling extra prompts (up to
`max_samples_multiplier×` the batch) until a full batch of non-zero-std groups is
assembled, so every training batch is full of informative groups.

### 3. Never-give-up retries

Rather than only dropping a zero-std group, requeue the **same prompt** for
another rollout at a later policy version:

- `--never_give_up <p>` — requeue each zero-std unsolved prompt with probability
  `p ∈ [0, 1]`; or
- `--never_give_up_int <n>` — requeue up to `n` times per prompt.
  (The two are mutually exclusive.)

Mechanics:

- Prompt ids are `"{epoch}_{index}"`; each retry appends `_1`, `_2`, … so ids
  don't collide. `get_never_give_up_chain_id` maps every retry back to its base
  id.
- `NeverGiveUpAccumulationState` (held by the `DataPreparationActor`,
  lock-guarded, checkpointed) carries per-chain state across steps: buffered
  `GenerationResult`s, running best reward, response/reward-sum counts, and
  attempt count.
- **Acceptance** (`--never_give_up_accept_on`): a later attempt is accepted if it
  has non-zero std, or — `better` (default) — its max reward beats the chain's
  previous best, or — `different` — its reward differs from the previous best.
- A chain whose best reward reaches `max_possible_score` stops retrying and is
  recorded as solved/filtered. If `--never_give_up_int` retries run out, the
  chain is *given up* and dropped (logged in `filtered/given_up_prompts_resamples`).
- `--maintain_pending_ngu_age <steps>` bounds how stale buffered completions may
  be (in policy versions) before they're discarded instead of merged.

### 4. Merging retries into one training group

When a retry is finally accepted:

- `--maintain_pending_ngu_completions` (**on by default**): all buffered attempts
  for the chain are concatenated (`merge_generation_results`) into one logical
  prompt group. The group can therefore be larger than
  `num_samples_per_prompt_rollout` and now spans a range of rewards.
- `--maintain_ngu_completions_downsample`: after merging, trim the group to an
  equal number of correct and incorrect completions.
- `--maintain_pending_ngu_counts` (+ `--ngu_count_baseline`): instead of / in
  addition to keeping tensors, keep just the count and reward-sum of discarded
  attempts and fold them into the GRPO advantage **baseline** (the mean/std
  denominator) via `prompt_baseline_sample_counts` / `prompt_baseline_reward_sums`
  in `compute_grouped_advantages`.
- `--maintain_pending_ngu_count_rescale {ratio,anchor_pos,count_ratio}`: rescale
  the resulting advantages to compensate for the inflated baseline count.
- `--advantage_normalization_type centered` (used by all paper runs): subtract the
  group mean, do **not** divide by group std.

### 5. Metrics and resume

- Histograms: `filtered/prompts_resamples*` and
  `filtered/given_up_prompts_resamples*` (1-based attempt numbers), alongside the
  standard per-dataset filtered / solved / zero-reward prompt and completion
  counts.
- `never_give_up_state` is saved with the `DataPreparationActor` state and
  restored on resume; `--ignore_resume_never_give_up_state` starts the retry
  chains fresh.
