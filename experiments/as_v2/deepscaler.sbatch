#!/bin/bash
# DeepScaleR-10k on Qwen3-4B-Base, 4x H200 (2 learners + 2 vLLM engines). One arm per job.
#
# Submit from the repo root:
#   source experiments/as_v2/common.sh
#   sbatch $(as_slurm_flags 4) -J ds_asv2 experiments/as_v2/deepscaler.sbatch asv2
#
# Arms (loss: every arm keeps NGU's token-level TIS, cap 2):
#   grpo        GRPO + active sampling + score centering (SC), no KL                         [baseline]
#   ngu         Never Give Up p = 0.875, pending visits kept 16 steps, RSC (SC + KL 0.01)    [baseline]
#   asv2        hold visits until the prompt has 2 successes, train them as one pooled group,
#               prior cap 0.02, zero-sum subset with tau, visits kept 16 steps, RSC          [ours]
#   asv2_t1     same but trains at the first success ("NGU with our cap and tau"), RSC       [ablation]
#   asv2_full   asv2 but trains every rollout of a pooled group (tau tiny)                   [optional]
#   grpo_plain  GRPO + active sampling on the original loss (no SC)                          [control]
#
# Extra arguments after the arm are passed to grpo_fast.py (e.g. --as_cap 0.03).
# Env knobs: AS_STEPS (training steps, default 400), SEED (default 1), AS_TAG (suffix for the run name).
# The run name is fixed by arm/seed/tag, so a preempted + requeued job resumes from its checkpoint.
set -euo pipefail

ARM="${1:?usage: sbatch ... deepscaler.sbatch <grpo|ngu|asv2|asv2_t1|asv2_full|grpo_plain> [extra flags]}"
shift

REPO="${AS_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO}/experiments/as_v2/common.sh"
cd "${REPO}"

STEPS="${AS_STEPS:-400}"
SEED="${SEED:-1}"
RUN_NAME="ds_${ARM}_s${SEED}_audit1${AS_TAG:+_${AS_TAG}}"
RUN_DIR="${AS_RUNS}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"
export WANDB_RUN_ID="${RUN_NAME}"
export WANDB_RESUME=allow
# total_episodes = steps * prompts per step * rollouts per prompt
TOTAL_EPISODES=$((STEPS * 8 * 16))

SC_FLAGS=(--score_centering --sc_top_k "${SC_TOP_K:-128}")
RSC_FLAGS=("${SC_FLAGS[@]}" --rsc_beta "${RSC_BETA:-0.01}")
AGE="${AS_MAX_AGE:-16}"
ASV2_FLAGS=(--as_v2 --as_cap "${AS_CAP:-0.02}" --as_max_visit_age "${AGE}" --loss_denominator "${AS_LOSS_DENOM:-131072}")

case "${ARM}" in
    grpo)        ARM_FLAGS=(--never_give_up 0.0 "${SC_FLAGS[@]}") ;;
    grpo_plain)  ARM_FLAGS=(--never_give_up 0.0) ;;
    ngu)         ARM_FLAGS=(--never_give_up 0.875 --maintain_pending_ngu_age "${AGE}" "${RSC_FLAGS[@]}") ;;
    asv2)        ARM_FLAGS=("${ASV2_FLAGS[@]}" --as_target_successes 2 "${RSC_FLAGS[@]}") ;;
    asv2_t1)     ARM_FLAGS=("${ASV2_FLAGS[@]}" --as_target_successes 1 "${RSC_FLAGS[@]}") ;;
    asv2_full)   ARM_FLAGS=("${ASV2_FLAGS[@]}" --as_target_successes 2 "${RSC_FLAGS[@]}"
                            --as_adapt_tau False --as_tau 0.02 --as_tau_min 0.02) ;;
    *)
        echo "unknown arm ${ARM}" >&2
        exit 2
        ;;
esac

WANDB_FLAGS=(--wandb_project "${WANDB_PROJECT}")
if [ -n "${WANDB_ENTITY}" ]; then WANDB_FLAGS+=(--wandb_entity "${WANDB_ENTITY}"); fi

source "${REPO}/experiments/as_v2/_ray.sh"

echo "[as_v2] arm=${ARM} run=${RUN_NAME} steps=${STEPS} host=$(hostname) git=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
uv run --frozen open_instruct/grpo_fast.py \
    "${DEEPSCALER_COMMON_FLAGS[@]}" \
    "${ARM_FLAGS[@]}" \
    "${WANDB_FLAGS[@]}" \
    --seed "${SEED}" \
    --exp_name "${RUN_NAME}" \
    --run_name "${RUN_NAME}" \
    --output_dir "${RUN_DIR}/output" \
    --local_metrics_dir "${RUN_DIR}/metrics" \
    --checkpoint_state_dir "${RUN_DIR}/ckpt" \
    --total_episodes "${TOTAL_EPISODES}" \
    "$@"
