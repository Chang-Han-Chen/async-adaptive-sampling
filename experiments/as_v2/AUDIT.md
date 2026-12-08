# AS-v2 preflight, December 5, 2026

## Local evidence

| Check | Expected outcome | Observed outcome |
|---|---|---|
| Per-visit gradient | Averaging all equally likely subsets gives every rollout its full leave-one-out coefficient. Every selection sums to zero. | Passed for group sizes 2 through 8, every mixed success count and every possible common-side subset size. |
| Packed learner gradient | The gradient matches a direct sum over the selected response tokens, including when a learner gets a zero-loss padding pack. | Across 1,000 CPU cases with unequal lengths and up to eight simulated ranks, the largest absolute error was `6.05e-7`. |
| Sampler restart | With deterministic generation and completion order, resuming a consumed learner step reproduces the pending requests, subsequent packed batches, RNG and token counters of an uninterrupted run. | Passed for five seeds each of AS-v2, NGU and GRPO. These tests ran the data-prep and packing code with simulated queues and generation. |
| Optimizer restart | A two-rank ZeRO-2 learner with momentum should reach the same hand-computed weights after one more update, whether it resumes or continues. | Torch 2.10.0 and DeepSpeed 0.18.4 on CPU/Gloo produced `[0.6875, 0.375]` on both ranks in both runs. |
| Delayed evaluation | One delayed round should skip the overlapping interval and still cover every prompt exactly once. | In a driver fixture, the step-12 round spanned the step-14 interval and the next round started at 16. |
| Held-out data | 128 distinct DeepScaleR questions must be absent from training, and the prompt-length filter must retain all evaluation questions. | The original split leaked two questions. The corrected split has 9,872 training rows and zero exact prompt overlaps. All 128 DeepScaleR and all 30 AIME questions survived tokenization and filtering. |

The DeepScaleR source revision was `c311cf2905cb2ccdb9d3a91f234992d29002b0ad`. All 10,000 rows had 32 prior draws.
All 5,604 rows of GSM8K-harder at `104c2262f7c2bbcc93cc3857e10a62e3696d40a9` had 512.
The overlap check compares prompt text. Semantically equivalent questions with different wording can remain.

## Changes that affect the experiment

- Checkpoints now capture the sampler at the step consumed by the learner, including outstanding requests. Inference waits for every engine to acknowledge the restored weights before accepting the first prompt.
- An ineligible prompt stays in the paused pool if the retry threshold rises while it is waiting to resume.
- Both local Parquet discovery and cache identity now account for the input file. The launchers keep scalar metrics on disk, and a restart archives the abandoned tail beyond the checkpoint.
- The comparison uses the compute range covered by evaluations from every arm. Each observation records the range of model versions at rollout dispatch. A round spanning multiple versions gives an approximate policy comparison.

## GPU smoke tests

Follow the [Slurm runbook](RUNBOOK.md). Run the 30-step GSM8K AS-v2 smoke, interrupt just its Slurm step after the step-10 checkpoint finishes, and restart under the same run name. Verify model and optimizer step, sampler counters, per-visit zero sum, evaluation coverage and compute continuity. Run the NGU smoke as the baseline check.

After both pass, run AS-v2, NGU, GRPO and AS-v2 with all mixed-visit rollouts, serially at four GPUs per arm. Use held-out pass@1 at shared measured compute as the primary endpoint. Comparing the two AS-v2 arms isolates rollout subsampling. Comparing AS-v2 with NGU changes the sampler, advantage calculation and loss normalization together.

Live CUDA, NCCL, FlashAttention, vLLM generation, and Slurm process restart remain GPU checks. Async replay regenerates outstanding requests with restored weights, so production samples can differ from an uninterrupted trajectory. Record elapsed GPU-hours alongside the token proxy, including work repeated after interruption.
