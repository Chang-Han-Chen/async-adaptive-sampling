#!/bin/bash

EXP_NAME="qwen3_4b_base_deepscaler"
RUN_NAME="${RUN_NAME:-${EXP_NAME}_$(date +%Y%m%d_%H%M%S)}"

MODEL_NAME_OR_PATH="Qwen/Qwen3-4B-Base"

DATASETS="mnoukhov/deepscaler-10k-qwen3-4b-base-32samples-quartiles 1.0"
DATASET_SPLITS="train"

LOCAL_EVALS="allenai/aime_2025_openinstruct 1.0"
LOCAL_EVAL_SPLITS="train"

# Beaker/mason infra -- set these to your own Beaker image, workspace, cluster, and budget.
BEAKER_IMAGE="${BEAKER_IMAGE:-your-beaker-user/open_instruct}"
WORKSPACE="${WORKSPACE:-your-beaker-workspace}"
CLUSTER="${CLUSTER:-your-beaker-cluster}"
BUDGET="${BUDGET:-your-beaker-budget}"
PRIORITY="${PRIORITY:-high}"

uv run mason.py \
    --task_name ${EXP_NAME} \
    --description "${RUN_NAME}" \
    --cluster ${CLUSTER} \
    --workspace ${WORKSPACE} \
    --priority ${PRIORITY} \
    --pure_docker_mode \
    --image ${BEAKER_IMAGE} \
    --preemptible \
    --num_nodes 1 \
    --gpus 8 \
    --budget ${BUDGET} \
    -- \
uv run open_instruct/grpo.py \
    --run_name "${RUN_NAME}" \
    --exp_name "${EXP_NAME}" \
    --eval_pass_at_k 32 \
    --eval_top_p 0.95 \
    --vllm_top_p 1.0 \
    --beta 0.0 \
    --async_steps 4 \
    --active_sampling \
    --inflight_updates \
    --advantage_normalization_type centered \
    --num_samples_per_prompt_rollout 16 \
    --num_unique_prompts_rollout 8 \
    --num_mini_batches 1 \
    --learning_rate 1e-6 \
    --per_device_train_batch_size 1 \
    --temperature 1.0 \
    --dataset_mixer_list $DATASETS \
    --dataset_mixer_list_splits $DATASET_SPLITS \
    --dataset_mixer_eval_list $LOCAL_EVALS \
    --dataset_mixer_eval_list_splits $LOCAL_EVAL_SPLITS \
    --max_prompt_token_length 2048 \
    --response_length 8192 \
    --pack_length 10240 \
    --model_name_or_path ${MODEL_NAME_OR_PATH} \
    --chat_template_name qwen_instruct_user_boxed_math \
    --non_stop_penalty False \
    --total_episodes 256000 \
    --fsdp_shard_degree 4 \
    --fsdp_num_replicas 1 \
    --activation_memory_budget 0.5 \
    --num_learners_per_node 4 \
    --vllm_num_engines 4 \
    --vllm_tensor_parallel_size 1 \
    --lr_scheduler_type constant \
    --max_grad_norm 5.0 \
    --apply_verifiable_reward true \
    --seed 1 \
    --local_eval_every 100 \
    --save_freq 100 \
    --checkpoint_state_freq 100 \
    --gradient_checkpointing \
    --with_tracking \
    --vllm_enable_prefix_caching \
    --clip_higher 0.272 \
    --truncated_importance_sampling_ratio_cap 2.0 \
    --mask_truncated_completions False \
    --load_ref_policy False \
    --keep_last_n_checkpoints 3 \
    --push_to_hub False $@
