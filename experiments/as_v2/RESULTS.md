# Early results (two training seeds, December 2026)

**Summary. GRPO leads NGU on mean matched-compute DeepScaleR pass@1 in both seeds. In Seed 2, the no-retry
subsampling recipe used 41.5% less of the training-token proxy than GRPO. At the largest shared budget its
pass@1 was 0.27 percentage points higher, with a paired 95% interval of [−2.32, +2.93].** These are early results
from two training seeds, with the no-retry control run in one seed.

## Setup

| | |
|---|---|
| Model | Qwen3-4B-Base |
| Training data | DeepScaleR, 9,753 prompts after a reference audit, each with a pass-rate prior from up to 32 graded draws of the base model |
| Run length | 400 learner steps, 8 prompts × 16 rollouts per step, learning rate 1e-6 |
| Hardware | 4 GPUs: 2 learners and 2 vLLM engines |
| Held-out set | 128 DeepScaleR prompts with a base-model prior between 3% and 25%, 32 draws per prompt per checkpoint |
| Second test set | AIME 2025, 30 problems, 32 draws each, final checkpoint only |
| Compute | generated response tokens + 3 × trained response tokens ("token-equivalents") |

Arms:

| Arm | Sampling rule | Loss |
|---|---|---|
| GRPO | skips all-pass and all-fail groups, refills the batch | TIS + score centering |
| NGU | retries all-fail groups with probability 0.875, merges attempts | TIS + score centering + KL |
| AS-v2 | holds visits until 2 successes, pooled, cap 0.02, subsampled | TIS + score centering + KL |
| AS-v2 target-one (seed 1 only) | as AS-v2, but trains at the first success | TIS + score centering + KL |
| No-retry subsampling (seed 2 only) | AS-v2's single-visit selection without retries | TIS + score centering, AS-v2 coefficients and fixed denominator, no KL |

## Final checkpoints

Pass@1 averages each prompt's success rate over its graded draws. Pass@32 is the share of prompts solved at least
once, among prompts whose 32 draws were all gradable.

**Seed 2** (all arms evaluated on frozen step-400 checkpoints):

| Arm | Compute (M) | Held-out pass@1 | Held-out pass@32 | AIME pass@1 | AIME pass@32 |
|---|---:|---:|---:|---:|---:|
| GRPO | 559.0 | 43.41% | 92.56% | 19.79% | 43.33% |
| NGU | 619.4 | 40.97% | 93.33% | 18.44% | 60.00% |
| AS-v2 | 525.4 | 40.75% | 93.55% | 18.44% | 33.33% |
| No-retry subsampling | 326.9 | 41.45% | 91.06% | 19.48% | 43.33% |

**Seed 1.** The AS-v2 endpoint used online policy 399. The other hard-holdout endpoints were frozen step-400
checkpoints. The AIME columns in the Seed 2 table give the completed contest results.

| Arm | Compute (M) | Held-out pass@1 | Held-out pass@32 |
|---|---:|---:|---:|
| GRPO | 569.6 | 40.71% | 93.22% |
| NGU | 769.8 | 39.92% | 96.72% |
| AS-v2 (in-loop evaluation) | 443.7 | 41.88% | 93.39% |
| AS-v2 target-one | 227.3 | 39.33% | 92.68% |

## Paired comparisons (seed 2)

Differences are in percentage points on held-out pass@1, with 95% intervals from a paired bootstrap over the 128
prompts. The intervals describe prompt-to-prompt variation within this one training seed. They say nothing about
seed-to-seed variation.

| Comparison | Mean over the pair's shared compute range | At the pair's largest shared budget |
|---|---:|---:|
| AS-v2 − NGU | +3.37 [+2.03, +4.73] | +0.64 [−2.64, +3.97] |
| No-retry subsampling − GRPO | +2.17 [+0.98, +3.38] | +0.27 [−2.32, +2.93] |
| NGU − GRPO | −2.56 [−3.88, −1.28] | −3.00 [−5.14, −0.89] |

At equal learner steps, the no-retry subsampling arm trails GRPO by 1 to 6 points through step 250 and finishes 1.97
points behind [−4.59, +0.76], having used 58% of GRPO's compute. A paired AS-v2 − GRPO comparison has not been
computed yet.

## What we read from this

- **Cost is the consistent effect.** No-retry subsampling reached GRPO's range of accuracy with 58% of its compute in
  seed 2. AS-v2 used 78% of GRPO's compute in seed 1 and 94% in seed 2.
- **Accuracy differences at the final checkpoint are small.** Where a paired interval was computed it includes
  zero, except for GRPO ahead of NGU in seed 2. AS-v2 finished 2.7 points below GRPO in seed 2; that pair has no
  interval yet.
- **AS-v2 concentrates its AIME successes on fewer problems.** In seed 2 it and NGU produced the same number of
  correct AIME draws, spread over 10 problems for AS-v2 and 18 for NGU. We do not yet know why.
- **NGU's advantage depended on the evaluation.** GRPO led NGU on mean matched-compute DeepScaleR pass@1 in both seeds.
  NGU solved 18 of 30 AIME prompts within 32 draws in Seed 2, compared with 13 for GRPO.

## Caveats

- **One event dominates the curves.** In seed 1, in every arm with recorded response lengths, held-out pass@1
  jumps when the mean response length grows from about 1,200 to about 3,000 tokens or more, and the arms make that
  switch at different steps. Comparisons at a fixed step or a fixed compute are strongly affected by when the
  switch happens.
- **The loss differs between arms.** NGU and AS-v2 have the KL term and GRPO does not, so those comparisons change
  the sampling rule and the loss together. A GRPO run with the KL term has not been done.
- **The held-out set excludes the hardest prompts.** It was drawn from prompts with a 3% to 25% prior. About 19% of
  the training prompts had no success in their 32 prior draws, and nothing here measures progress on prompts like
  those.
- **The no-retry control stayed in its first pass.** It consumed 4,906 of 9,753 training rows, with zero visits
  consumed from later passes. The data-scarce, repeated-pass setting remains open.
- **With the cap fixed at 0.02, AS-v2 gives up on zero-prior prompts after one all-fail visit**, because their
  posterior pass rate is then exactly zero.
- **Compute is a token proxy.** It excludes prompt tokens, evaluation, padding and idle GPU time.
