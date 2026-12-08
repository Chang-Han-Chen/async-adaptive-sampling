#!/bin/bash
# One-time setup on Slurm. Run from the repo root on a login node.
#
#   bash experiments/as_v2/setup_slurm.sh
#
# What it does:
#   1. installs uv if missing
#   2. builds the Python env on shared storage with uv sync --frozen inside a one-GPU Slurm step
#   3. verifies the GPU stack and runs AS-v2 regression tests in the same allocation
#   4. applies the DeepScaleR audit and rebuilds the priors from archived and fresh draws.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AS_REPO="${AS_REPO:-${REPO}}"
source "${REPO}/experiments/as_v2/common.sh"
cd "${REPO}"

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup] installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "[setup] building env at ${UV_PROJECT_ENVIRONMENT} on a GPU node"
if [ -n "${AS_ALLOCATION_ID:-}" ]; then
    allocation=(--jobid="${AS_ALLOCATION_ID}" --exact)
else
    allocation=(--time=02:00:00)
    if [ -n "${AS_PARTITION}" ]; then allocation+=(-p "${AS_PARTITION}"); fi
    if [ -n "${AS_NODE}" ]; then allocation+=(--nodelist="${AS_NODE}"); fi
    if [ -n "${AS_QOS}" ]; then allocation+=(-q "${AS_QOS}"); fi
fi
srun "${allocation[@]}" --gpus=1 -c 8 --mem=32G bash -s <<'SETUP'
set -euo pipefail
cd "${AS_REPO}"
source experiments/as_v2/common.sh
source experiments/as_v2/_ray.sh
uv sync --frozen
if [[ ! -x "${DEEPSCALER_GRADER_PYTHON}" ]]; then
    uv venv --python "${UV_PROJECT_ENVIRONMENT}/bin/python" "$(dirname "$(dirname "${DEEPSCALER_GRADER_PYTHON}")")"
fi
uv pip install --python "${DEEPSCALER_GRADER_PYTHON}" -r open_instruct/deepscaler_grader/requirements.txt
uv run --frozen python -c 'import torch, vllm, deepspeed; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "vllm", vllm.__version__); assert torch.cuda.is_available()'
uv run --frozen pytest -q \
    open_instruct/test_adaptive_v2.py open_instruct/test_data_loader_as_v2.py open_instruct/test_score_centering.py \
    open_instruct/test_vllm_utils.py::TestRolloutSeeds open_instruct/test_vllm_utils.py::TestProcessRequest \
    open_instruct/test_local_metrics.py open_instruct/test_local_dataset_cache.py \
    open_instruct/test_grpo_fast.py::TestSetupRuntimeVariables open_instruct/test_grpo_fast.py::TestFinalEvalWait \
    open_instruct/test_grpo_fast.py::TestRscLearnerStep \
    open_instruct/test_grpo_fast.py::TestAccumulateInferenceBatches::test_unresolved_draws_keep_compute_and_eval_identity \
    open_instruct/test_grpo_fast.py::TestAccumulateInferenceBatches::test_unresolved_as_v2_visits_preserve_cost_and_pool_only_known_draws \
    open_instruct/test_pass_at_k.py open_instruct/deepscaler_grader/test_grading.py \
    open_instruct/test_ground_truth_utils.py::TestDeepScaleRRouting \
    scripts/as_v2/test_experiment_tools.py scripts/as_v2/test_deepscaler_audit.py scripts/as_v2/test_replay_deepscaler_priors.py
SETUP

echo "[setup] DeepScaleR splits"
uv run --frozen python scripts/as_v2/make_splits.py \
    --dataset mnoukhov/deepscaler-10k-qwen3-4b-base-32samples-quartiles \
    --revision c311cf2905cb2ccdb9d3a91f234992d29002b0ad \
    --deepscaler-audit --out-dir "${AS_DEEPSCALER_DATA}/split" --heldout-size 128 --min-rate 0.03 --max-rate 0.25

# The released completions can be rescored on CPU independently of GPU availability.
srun "${allocation[@]}" -c 8 --mem=24G \
    uv run --frozen python -m scripts.as_v2.replay_deepscaler_priors \
    --prepared-dir "${AS_DEEPSCALER_DATA}/split" --work-dir "${AS_DEEPSCALER_DATA}/replay_work" \
    --out-dir "${AS_DEEPSCALER_DATA}/replayed" --workers 6

# Only corrected questions without reusable responses reach vLLM.
srun "${allocation[@]}" --gpus=1 -c 8 --mem=48G bash experiments/as_v2/prior.sbatch \
    --only-missing --dataset "${AS_DEEPSCALER_DATA}/replayed/train_pending_priors.parquet" \
    --model Qwen/Qwen3-4B-Base --model-revision "${AS_DEEPSCALER_MODEL_REVISION}" \
    --num-samples 32 --temperature 1 --top-p 1 --shard-size 2 --save-completions \
    --work-dir "${AS_DEEPSCALER_DATA}/fresh_prior_work" --output-parquet "${AS_DEEPSCALER_DATA}/train.parquet"

uv run --frozen python scripts/as_v2/prepare_aime.py --output "${AS_DATA}/deepscaler/aime_2025.parquet"

echo "[setup] done. Next: experiments/as_v2/RUNBOOK.md, step 2 (smoke test)."
