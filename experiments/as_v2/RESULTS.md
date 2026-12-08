# Early results (two training seeds, December 2026)

**Selective rollout training improved compute efficiency in our short-horizon runs.** At step 400 in Seed 2,
no-retry subsampling used **41.5% less estimated training compute** than GRPO. It averaged **2.17 percentage
points higher** on hard DeepScaleR pass@1 over their shared compute range (paired 95% interval [0.98, 3.38]).
Both policies solved **13 of 30 AIME problems** within 32 draws at their final budgets. Full AS-v2 averaged
**3.37 points higher** than NGU on hard pass@1 over their shared compute range (paired 95% interval [2.03, 4.73])
in the same seed. The no-retry comparison is from one training seed.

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

## Where retries fit

Our runs stopped at 400 learner updates. The no-retry control consumed 4,906 of 9,753 training prompts in its
first pass. Fresh prompts were still available. The original NGU DeepScaleR study matched runs at approximately
120 H100 GPU-hours, with its fastest reported run reaching 1,000 learner updates. Longer runs with repeated
exposure to a fixed prompt pool are a natural next test for prior-guided retries. [NGU experimental setup](https://arxiv.org/html/2609.13443v1)

NGU showed broader AIME coverage in Seed 2. It solved 18 of 30 problems within 32 draws, compared with 13 for
GRPO. NGU and AS-v2 produced the same number of correct AIME draws, spread across 18 problems for NGU and
10 for AS-v2.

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
- **With the cap fixed at 0.02, AS-v2 gives up on zero-prior prompts after one all-fail visit**, because their
  posterior pass rate is then exactly zero.
- **Compute is a token proxy.** It excludes prompt tokens, evaluation, padding and idle GPU time.
