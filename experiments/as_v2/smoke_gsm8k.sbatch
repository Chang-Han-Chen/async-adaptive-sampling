#!/bin/bash
# End-to-end smoke test on 2 GPUs: Qwen2.5-0.5B-Instruct on GSM8K (the NGU paper's small setup, which ships with a
# 512-sample prior), 30 training steps by default (AS_STEPS), one eval. Run it before any DeepScaleR job.
# Arms: grpo_plain (original loss), grpo (SC), grpo_rsc (SC + KL), ngu, asv2, asv2_t1.
#
#   source experiments/as_v2/common.sh
#   sbatch $(as_slurm_flags 2) -J smoke_asv2 experiments/as_v2/smoke_gsm8k.sbatch asv2
#   AS_STEPS=200 sbatch $(as_slurm_flags 2) -J ctl_grpo experiments/as_v2/smoke_gsm8k.sbatch grpo
set -euo pipefail

ARM="${1:-asv2}"
shift || true

REPO="${AS_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO}/experiments/as_v2/common.sh"
cd "${REPO}"

RUN_NAME="smoke_gsm8k_${ARM}${AS_TAG:+_${AS_TAG}}"
RUN_DIR="${AS_RUNS}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"
export WANDB_RUN_ID="${RUN_NAME}"
export WANDB_RESUME=allow
STEPS="${AS_STEPS:-30}"

SC_FLAGS=(--score_centering --sc_top_k "${SC_TOP_K:-128}")
RSC_FLAGS=("${SC_FLAGS[@]}" --rsc_beta "${RSC_BETA:-0.01}")
ASV2_FLAGS=(--as_v2 --as_cap 0.05 --as_max_visit_age 16 --loss_denominator 65536)

case "${ARM}" in
    grpo_plain) ARM_FLAGS=(--never_give_up 0.0) ;;
    grpo)       ARM_FLAGS=(--never_give_up 0.0 "${SC_FLAGS[@]}") ;;
    grpo_rsc)   ARM_FLAGS=(--never_give_up 0.0 "${RSC_FLAGS[@]}") ;;
    ngu)        ARM_FLAGS=(--never_give_up 0.875 --maintain_pending_ngu_age 16 "${RSC_FLAGS[@]}") ;;
    asv2)       ARM_FLAGS=("${ASV2_FLAGS[@]}" --as_target_successes 2 "${RSC_FLAGS[@]}") ;;
    asv2_t1)    ARM_FLAGS=("${ASV2_FLAGS[@]}" --as_target_successes 1 "${RSC_FLAGS[@]}") ;;
    *) echo "unknown arm ${ARM}" >&2; exit 2 ;;
esac

WANDB_FLAGS=(--wandb_project "${WANDB_PROJECT}")
if [ -n "${WANDB_ENTITY}" ]; then WANDB_FLAGS+=(--wandb_entity "${WANDB_ENTITY}"); fi

echo "[as_v2] run=${RUN_NAME} job=${SLURM_JOB_ID:-local} step=${SLURM_STEP_ID:-batch}"
source "${REPO}/experiments/as_v2/_ray.sh"

uv run --frozen open_instruct/grpo_fast.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --chat_template_name qwen_instruct_user_boxed_math \
    --dataset_mixer_list mnoukhov/gsm8k-train-harder-quartiles 1.0 \
    --dataset_mixer_list_splits train \
    --dataset_mixer_eval_list mnoukhov/gsm8k-platinum-openinstruct-qwen2.5-0.5b-instruct-1024samples-userprompt-quartiles 1.0 \
    --dataset_mixer_eval_list_splits test \
    --dataset_local_cache_dir "${AS_ROOT}/dataset_cache" \
    --max_prompt_token_length 512 \
    --response_length 2048 \
    --pack_length 4096 \
    --num_samples_per_prompt_rollout 16 \
    --num_unique_prompts_rollout 16 \
    --num_mini_batches 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-6 \
    --lr_scheduler_type constant \
    --beta 0.0 \
    --load_ref_policy False \
    --temperature 1.0 \
    --vllm_top_p 1.0 \
    --async_steps 1 \
    --inflight_updates \
    --active_sampling \
    --clip_higher 0.28 \
    --truncated_importance_sampling_ratio_cap 2.0 \
    --mask_truncated_completions False \
    --non_stop_penalty False \
    --apply_verifiable_reward true \
    --num_learners_per_node 1 \
    --vllm_num_engines 1 \
    --deepspeed_stage 2 \
    --vllm_enable_prefix_caching \
    --local_eval_every 20 \
    --checkpoint_state_freq 10 \
    --save_freq 1000 \
    --with_tracking "${AS_WITH_TRACKING}" \
    --push_to_hub False \
    --try_auto_save_to_beaker False \
    --seed 1 \
    --exp_name "${RUN_NAME}" \
    --run_name "${RUN_NAME}" \
    --output_dir "${RUN_DIR}/output" \
    --local_metrics_dir "${RUN_DIR}/metrics" \
    --checkpoint_state_dir "${RUN_DIR}/ckpt" \
    --total_episodes $((STEPS * 16 * 16)) \
    "${ARM_FLAGS[@]}" \
    "${WANDB_FLAGS[@]}" \
    "$@"
