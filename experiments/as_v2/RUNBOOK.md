# AS-v2 experiment runbook for Slurm

This guide covers dataset preparation, smoke tests and example training jobs. Configure your shared storage and
Slurm options through [`common.sh`](common.sh). See [the method note](../../AS_V2.md) and
[the early results](RESULTS.md).

**Goal of the first round: an early signal.** Does AS-v2 beat GRPO and Never Give Up (NGU) at equal compute on hard
DeepScaleR prompts, with nothing broken? Speed matters more than polish; correctness checks matter more than speed.

**Added after the preflight audit:** the hold-and-pool sampler (a prompt's visits are held until it has 2
successes, then trained as one pooled group), the score-centering loss (`--score_centering`, `--rsc_beta`), and the
request for vLLM's top-k log-probs that it needs. The DeepScaleR runs have since exercised all three on GPUs.

**Ground rules**

- Do not edit algorithm code (`open_instruct/adaptive_v2.py`, `open_instruct/score_centering.py`, the `as_v2` and
  top-k parts of `open_instruct/data_loader.py`, `vllm_utils.py` and `grpo_fast.py`).
  If something looks wrong, stop the affected runs and report: what you saw, the metric or log line, and the run
  name. Launch flags, Slurm settings and memory settings you may change; record every change in the report.
- Every run name is fixed by arm, seed and tag, so a preempted job that Slurm requeues resumes from its checkpoint.
  Never reuse a run name for a different configuration: set `AS_TAG=<something>` instead.
- Compare arms at **equal compute** (`compute/cost`), never at equal steps.

---

## 0. Cluster configuration

| Setting | Purpose |
|---|---|
| `AS_ROOT` | Work directory on storage shared by the login and GPU nodes. |
| `AS_REPO` | Checkout path. Defaults to the checkout containing `common.sh`. |
| `AS_PARTITION`, `AS_NODE`, `AS_QOS` | Optional scheduler settings selected for your cluster. Empty values use scheduler defaults. |
| `AS_ALLOCATION_ID` | Optional existing Slurm allocation for setup and explicit `srun` launches. |

Data, environments, caches and runs live under `AS_ROOT` by default. Slurm logs go to
`$AS_RUNS/slurm/<job name>_<job id>.out`. Check jobs with `squeue -u "$USER"` and
`sacct -j <id> --format=JobID,State,Elapsed,ExitCode`.

## 1. One-time setup (about 30–60 min)

```bash
git clone https://github.com/Chang-Han-Chen/async-adaptive-sampling.git
cd async-adaptive-sampling
export AS_ROOT=/path/to/shared/as-v2-runs
bash experiments/as_v2/setup_slurm.sh
```

`setup_slurm.sh` installs `uv` if needed, builds the environment on a GPU node, runs the AS-v2 unit tests, and
freezes the 128 held-out question IDs using the original 32-draw priors. It then applies 15 audited wording or answer
corrections, removes two training questions with missing diagrams and sets aside the 117 training references
listed in `scripts/as_v2/deepscaler_reference_findings_v1.json`. A CPU step regrades the published Qwen3-4B
responses against the updated answer keys. A one-GPU step generates 32 fresh draws for each rewritten question.
Both steps resume from shards. The final training file is `$AS_DEEPSCALER_DATA/train.parquet`. The held-out
file is `$AS_DEEPSCALER_DATA/replayed/heldout_hard.parquet`. All four arms use these files and the same pinned
DeepScaleR grader. Setup also
prepares 30 distinct AIME 2025 prompts. It tries the upstream AI2 dataset first. If that dataset is unavailable,
it uses the pinned public MathArena release and its numeric labels. Record the source printed by setup.

**Check before going on:**

- [ ] The env check prints `cuda True` and versions of torch and vLLM.
- [ ] The unit tests pass.
- [ ] The split step prints two lines like
      9,753 training rows and 128 held-out questions. Check the replay summary for invalid references
      and the resolved draw counts in the final priors.
- [ ] Optional but useful: `uv run --frozen pytest -q open_instruct/test_grpo_fast.py -k "never_give_up or accumulate"`
      passes (checks that the NGU code path still behaves as upstream; needs a GPU node: prefix with
      `srun --gpus=1 -c 8 --mem=64G`).

The default launch writes scalar metrics under `$AS_RUNS/<run>/metrics/`. For optional W&B tracking, configure
your normal W&B credentials and set `AS_WITH_TRACKING=True` before launching.

## 2. Smoke test and loss control on GSM8K (2 GPUs per run)

```bash
# From the checkout root.
source experiments/as_v2/common.sh
sbatch $(as_slurm_flags 2) -J smoke_asv2 experiments/as_v2/smoke_gsm8k.sbatch asv2
sbatch $(as_slurm_flags 2) -J smoke_ngu  experiments/as_v2/smoke_gsm8k.sbatch ngu
# Loss control, after both smoke tests pass (200 steps each): does SC / the KL term change plain GRPO?
AS_STEPS=200 AS_TAG=ctl sbatch $(as_slurm_flags 2) -J ctl_plain experiments/as_v2/smoke_gsm8k.sbatch grpo_plain
AS_STEPS=200 AS_TAG=ctl sbatch $(as_slurm_flags 2) -J ctl_sc    experiments/as_v2/smoke_gsm8k.sbatch grpo
AS_STEPS=200 AS_TAG=ctl sbatch $(as_slurm_flags 2) -J ctl_rsc   experiments/as_v2/smoke_gsm8k.sbatch grpo_rsc
```

Arms: `grpo_plain` (NGU's original loss), `grpo` (+ score centering), `grpo_rsc` (+ KL 0.01), `ngu` and `asv2` (both
with score centering + KL, visits kept 16 steps), `asv2_t1` (trains at the first success).

**Check for `smoke_gsm8k_asv2`** (per-step scalar files under `$AS_RUNS/smoke_gsm8k_asv2/metrics/`, plus `tail -f $AS_ROOT/runs/slurm/smoke_asv2_<id>.out`):

- [ ] It reaches step 30 and exits cleanly; an eval ran at step 20 (`eval/...pass_at_1` exists).
- [ ] `as/max_visit_advantage_sum_abs` is below `1e-3` at every step. **If not, stop everything and report: the zero-sum
      guarantee is broken.**
- [ ] The native vLLM request returns one sampled-token log-prob and the requested top-k for each generated token.
      Record the exact error if vLLM rejects `max_logprobs` or the returned rows fail validation.
- [ ] `sc/sampler_tail_mass`: report its mean (expected below 0.01 at top-128).
- [ ] `sc/kl_learner_to_sampler` is small and non-negative (order 1e-3 to 1e-1) and does not grow without bound.
- [ ] `as/step_trained_groups` and `as/retries_total` grow; `as/held_successes_expired_total` stays small.
- [ ] `as/step_trained_rollout_fraction` is below 1 (subsampling is active) and above 0.
- [ ] `as/visits_total`, `as/done_total` grow; `as/tau` moves away from 0.3 and settles (anything in 0.1–0.6 is fine).
- [ ] `compute/cost` increases every step.
- [ ] No `ValueError: as_v2 needs binary rewards` in the log.

**Existing allocation.** If the four GPUs are already allocated, export `AS_ALLOCATION_ID` with the assigned job ID
before setup. Launch experiments as steps inside it. For example, from the repo with `common.sh` sourced:

```bash
srun --jobid="$AS_ALLOCATION_ID" --exact -N1 -n1 -c16 --gpus=2 bash experiments/as_v2/smoke_gsm8k.sbatch asv2
```

To test interruption, read `job=` and `step=` from this smoke run’s log. After its checkpoint save has completed,
signal only this numbered smoke step with `scancel --signal=TERM <jobid>.<stepid>`. Relaunch the **same** smoke
command with the same `AS_TAG` and checkpoint directory. A requeue of the enclosing allocation affects other steps.
For each DeepScaleR arm use the same `srun` form with `-c32 --gpus=4 bash experiments/as_v2/deepscaler.sbatch <arm>`.
Run one arm at a time.

**Standalone batch job resume test:** after the log shows a checkpoint at step 10 or 20, run
`scontrol requeue <job id>`. The job restarts with the same run name. Check that training continues from the saved
step (not from 0) and verify the restored checkpoint step in the restart log. Compare the saved step and first resumed step
for `as/visits_total` and `compute/cost`, and verify both attempts use the same local metrics directory. If tracking is enabled, also check the W&B run ID. The new attempt
must process another update and finish at step 30.
If they reset, report it (the comparison at equal compute depends on these counters).

**Check for `smoke_gsm8k_ngu`:** reaches step 30; `compute/cost` and `sc/*` are logged; no `as/*` metrics (expected).

**Loss control:** compare the three `ctl` runs at matched `compute/cost` with the script in §4 and report each
final eval accuracy. Report `val/actor_tokens_per_second` for both `grpo_plain` (HTTP, sampled-token log-probs) and
`grpo` (native vLLM, top-128) to measure the throughput difference between the two rollout configurations.
If generation is more than ~1.5× slower, rerun the `grpo`
control for 30 steps with `SC_TOP_K=64 AS_TAG=k64` and then `SC_TOP_K=32 AS_TAG=k32`, and report tokens per second and
`sc/sampler_tail_mass` for each before starting §3. Do not pick a smaller k yourself: every arm must use the same k.

## 3. Early-signal runs on DeepScaleR (4 GPUs each)

Model Qwen3-4B-Base, 8 prompts × 16 rollouts per step, responses up to 8192 tokens, 400 steps per arm, seed 1.
Evaluate 128 held-out hard prompts (`math_deepscaler_heldout_hard`, prior pass rate 3–25%) every 50 steps and the
30 AIME 2025 prompts at step 400 only. Draw 32 completions per prompt from each frozen policy.

The reported frozen evaluations used a separate coordinator. The example batch launcher below runs inline
evaluation by default. To export frozen policies, set `--local_eval_every -1 --save_freq -1` and provide absolute
`--offline_eval_snapshot_dir` and `--offline_eval_metadata_dir` paths. Use `--offline_eval_snapshot_interval 50`
with `--checkpoint_state_freq 25`. When using archive receipts, set `AS_OFFLINE_EVAL_ARCHIVE_HOST` to the
expected archive host. Label the early online AS-v2 evaluations with their policy-version provenance.

At a scheduled save, the learner finishes writing a consistent checkpoint locally and records its location.
It can then start the next update while the archive worker copies that checkpoint. Several uploads can be
pending at once. If local disk and reserved RAM both lack room, the next required save waits for space.

After the four training runs finish, four single-GPU vLLM engines generate for ready frozen policies. Each
prompt and draw has a stable identity for resuming interrupted work. Grade the saved generations on CPUs after
generation completes. Remove temporary evaluation copies once every required generation and grade is verified.
Keep the four portable final models, resumable training checkpoints and scored research outputs.

| Order | Arm | Run name | What it is |
|---|---|---|---|
| 1 | `asv2` | `ds_asv2_s1_audit1` | Ours: hold visits until the prompt has 2 successes, train them as one pooled zero-sum group; cap 0.02, τ; visits kept 16 steps; loss TIS + SC + KL |
| 2 | `ngu` | `ds_ngu_s1_audit1` | Never Give Up, p = 0.875, pending completions kept 16 steps; loss TIS + SC + KL |
| 3 | `grpo` | `ds_grpo_s1_audit1` | GRPO + active sampling, no retries; loss TIS + SC (no KL) |
| 4 | `asv2_t1` | `ds_asv2_t1_s1_audit1` | Ablation: as `asv2` but trains at the first success ("NGU with our cap and τ") |

Additional controls are `asv2_full` (trains every rollout of a pooled group) and `grpo_plain` (original loss).

After both GSM8K smoke tests and the AS-v2 requeue check pass, run one four-GPU arm at a time. Each job uses
two learner GPUs and two generation GPUs. In the active allocation, the series controller submits each remaining
arm after verifying the preceding training run. The following is the standalone launch form for a separate run.

```bash
# From the checkout root.
source experiments/as_v2/common.sh
# Use one of asv2, ngu, grpo, asv2_t1, in that order.
arm=asv2
sbatch $(as_slurm_flags 4) -J "ds_${arm}" experiments/as_v2/deepscaler.sbatch "${arm}"
```

Unmeasured estimate: about a minute per step plus 10–20 minutes per eval, so roughly 5–12 hours per arm. If the first
20 steps imply more than ~14 hours for an arm, report before continuing. Record the real wall-clock time per step from the first 20 steps of each arm in the report.

### What to watch (check each run about every hour)

| Metric | Healthy | Act if |
|---|---|---|
| `as/max_visit_advantage_sum_abs` (asv2 arms) | < 1e-3 | Above: stop all asv2 runs, report (bug). |
| `as/tau` (asv2 only) | settles, typically 0.1–0.5 | Stuck at `as_tau_min` (0.02) or `as_tau_max` (1.0) for > 50 steps: report. |
| `as/step_trained_rollout_fraction` (asv2) | 0.2–0.9 | Inspect persistent 1.0 in `asv2`. The denominator includes single-outcome visits, so even `asv2_full` can be below 1. |
| `as/paused_pool`, `as/retries_total` | grow slowly | Paused pool above ~80% of `as/fresh_prompts`: report (cap too high for this model). |
| `as/held_successes_expired_total` vs `as/done_total` (asv2) | expired is a small fraction of done | Expired above half of done: report (the 16-step age limit is binding). |
| `as/held_successes_discarded_total`, `as/pool_age_hist` (asv2) | — | Report typical values. |
| `sc/kl_learner_to_sampler` (all SC arms) | small and bounded | Grows steadily over 100+ steps: report. |
| `val/tis_clipfrac` | small | Above ~0.2: report. |
| `time/generation_idle_waiting_for_trainer` | — | Report typical value (shows whether training or generation is the bottleneck). |
| `compute/cost` per step | similar order across arms | One arm more than 3x another per step: report, keep running. |
| `val/stop_rate`, `val/sequence_lengths` | stop rate stays high; lengths drift slowly | Stop rate below 0.5 or lengths hitting 8192 for most samples: report. |
| `eval/math_deepscaler_heldout_hard/pass_at_1` | roughly flat or rising | Drops by half from its first observed evaluation: report. |
| Slurm state | RUNNING, or PENDING/REQUEUED after preemption | FAILED: read the log tail, see below. |

Exact eval metric names follow `eval/<dataset column>/pass_at_<k>`. The held-out set is `math_deepscaler_heldout_hard`; for
AIME, look up the name in the eval scalar files (search `eval/` and `pass_at_32`) and write it in the report.

### Common failures

| Symptom | Fix |
|---|---|
| vLLM rejects `logprobs` as too large | The engine's `max_logprobs` should follow `--sc_top_k` (set through `OPEN_INSTRUCT_SC_TOP_K`). If vLLM still rejects it, report the message. |
| CUDA OOM on a learner | The score-centering path keeps a float32 copy of the logits. Add `--deepspeed_stage 3` after the arm name: `... deepscaler.sbatch asv2 --deepspeed_stage 3`. Use a new `AS_TAG`, and apply the same change to every arm. |
| CUDA OOM in vLLM | Add `--vllm_gpu_memory_utilization 0.8` (same rule: every arm, new tag). |
| Ray fails to start / "address already in use" | Another job used the same port. Inspect the job log and the allocated devices. Each job starts a driver-owned local Ray cluster. |
| `as_v2 needs prior columns` | The training file lacks `pass_count` / `num_samples`. Rerun the split step of `setup_slurm.sh`. |
| `as_v2 requires a constant --loss_denominator` | A flag override removed it. Do not pass `--loss_denominator token` to asv2 arms. |
| Preempted and stuck PENDING | Normal; it resumes when GPUs free up. If it waits more than ~6 h, report. |
| HF download errors | Check available space at `HF_HOME` with `df -h "$HF_HOME"`. |

## 4. Analysis

For frozen evaluation, record each checkpoint's exact training cost, split, pass@1, pass@32, eligible prompt
counts and unresolved draws. Compare the DeepScaleR curves over the compute range covered by the compared arms.
Report AIME for each final checkpoint alongside that arm's actual training cost. Each arm contributes one AIME point.

For historical online evaluations, this command plots the range of policy versions during each evaluation.

```bash
uv run --frozen python scripts/as_v2/compare_runs.py --local-runs-dir "$AS_RUNS" \
    --runs ds_asv2_s1_audit1 ds_ngu_s1_audit1 ds_asv2_t1_s1_audit1 ds_grpo_s1_audit1 --out-dir $AS_ROOT/results/early_signal
```

It writes `history.csv`, one plot per eval metric (metric vs `compute/cost`), and `summary.md`, which interpolates
each metric at the highest cost covered by evaluations from every arm, and at half that cost when covered.
For each evaluation the plot shows the cost at the mean policy version at dispatch and the range of costs across
the round. In-flight weight updates can affect a rollout after dispatch. Treat results from mixed versions as
approximate and avoid ranking close curves when this uncertainty could change their order.

**How to read it.** The primary metric is `eval/math_deepscaler_heldout_hard/pass_at_1` at matched compute. The 32 draws per prompt reduce sampling noise on these 128 fixed prompts. Pass@k averages over questions with at least k resolved draws. Compare the eligible prompt counts and unresolved draws alongside each score. One training seed does not estimate
variation across training seeds or establish statistical significance. AIME 2025
(30 problems) is noisier; report it but do not lean on it. `asv2` vs `asv2_t1` isolates waiting for the second
success. `asv2_t1` vs `ngu` changes the retry rule (prior cap), the subset (τ) and the loss denominator together.
`grpo` has no KL term, so its comparison with the other arms also changes the loss.

## 5. Report back

Record the following in your experiment report.

1. Local metrics paths and any W&B links, final step reached, wall-clock time, and time per step (first 20 steps).
2. `summary.md` (the matched-compute table) and the two main plots (held-out pass@1 and AIME pass@32 vs compute).
3. For asv2 arms at the end: `as/tau`, `as/cap`, `as/step_trained_rollout_fraction`, `as/paused_pool`,
   `as/fresh_prompts`, `as/retries_total`, `as/held_successes_expired_total`, `as/held_successes_discarded_total`,
   typical `as/pool_age_hist`, max of `as/max_visit_advantage_sum_abs` over the run.
   For every arm: typical `sc/sampler_tail_mass`, `sc/kl_learner_to_sampler`, `val/tis_clipfrac`,
   `time/generation_idle_waiting_for_trainer`.
4. The smoke-test checklist results, including the resume test, the generation slowdown from top-k logging, and
   the three loss-control results.
5. Every deviation from this runbook (flags, Slurm settings, reruns) and anything that looked wrong.

Do not draw conclusions beyond the numbers: say which arm is ahead at matched compute, by how much, and whether that is
robust to the eval version ranges. Report small and uncertain differences as inconclusive.

## Appendix: adding a dataset without a prior

```bash
source experiments/as_v2/common.sh
sbatch $(as_slurm_flags 4) -J prior experiments/as_v2/prior.sbatch \
    --dataset <hf dataset or .parquet> --split train --model Qwen/Qwen3-4B-Base \
    --work-dir $AS_ROOT/prior_work/<name> --output-parquet $AS_DATA/<name>_prior128.parquet
```

Do a dry run first by adding `--limit 16 --shard-size 8` and a throwaway `--work-dir`. At 128 draws per prompt and a
few thousand tokens per draw, 10k prompts is on the order of a few billion tokens, i.e. several hours on 4 GPUs: lower
`--num-samples` or `--max-tokens` for a rougher, cheaper prior. Then build splits with
`scripts/as_v2/make_splits.py --dataset $AS_DATA/<name>_prior128.parquet ...`.
