#!/bin/bash
# Estimate a K-draw pass-rate prior for a dataset that has none (scripts/as_v2/estimate_prior.py), on 4 GPUs.
# Preemption-safe: rerunning (or a Slurm requeue) skips finished shards.
#
#   source experiments/as_v2/common.sh
#   sbatch $(as_slurm_flags 4) -J prior experiments/as_v2/prior.sbatch \
#       --dataset <hf dataset or .parquet> --model Qwen/Qwen3-4B-Base \
#       --work-dir ${AS_ROOT}/prior_work/<name> --output-parquet ${AS_DATA}/<name>_prior128.parquet
#
# Defaults below (128 draws, 8192 tokens, 4 engines) can be overridden by passing the flag again.
set -euo pipefail

REPO="${AS_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO}/experiments/as_v2/common.sh"
cd "${REPO}"

NUM_GPUS=$(python3 -c "import os; v=os.environ.get('CUDA_VISIBLE_DEVICES',''); print(len([x for x in v.split(',') if x]) or 1)")
source "${REPO}/experiments/as_v2/_ray.sh"

uv run --frozen python -m scripts.as_v2.estimate_prior \
    --chat-template qwen_instruct_user_boxed_math \
    --num-samples 128 \
    --max-tokens 8192 \
    --num-engines "${NUM_GPUS}" \
    "$@"
