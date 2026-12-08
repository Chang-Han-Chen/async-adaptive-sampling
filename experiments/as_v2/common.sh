# Shared settings for AS-v2 experiments on a Slurm cluster.
# Configure your shared work directory and Slurm options through the environment.

# Store source, caches and checkpoints on the project filesystem shared by the login and GPU nodes.
export USER="${USER:-$(whoami)}"
export AS_ROOT="${AS_ROOT:-${HOME}/as-v2-runs}"
export AS_REPO="${AS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AS_DATA="${AS_DATA:-${AS_ROOT}/data}"          # prepared datasets (.parquet)
AS_DEEPSCALER_MODEL_REVISION=906bfd4b4dc7f14ee4320094d8b41684abff8539
export AS_DEEPSCALER_DATA="${AS_DATA}/deepscaler_audited_v1"
export DEEPSCALER_GRADER_PYTHON="${DEEPSCALER_GRADER_PYTHON:-${AS_ROOT}/grader_venv/bin/python}"
export AS_RUNS="${AS_RUNS:-${AS_ROOT}/runs}"          # outputs, checkpoints, logs per run

# Keep caches under the selected work directory.
export HF_HOME="${HF_HOME:-${AS_ROOT}/hf_home}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${AS_ROOT}/uv_cache}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${AS_ROOT}/venv}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${AS_ROOT}/triton_cache}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_${USER}}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export TOKENIZERS_PARALLELISM=false

# Weights & Biases. Set WANDB_ENTITY to your user or team; WANDB_API_KEY must be in the environment (or `wandb login`).
export AS_WITH_TRACKING="${AS_WITH_TRACKING:-False}"
export WANDB_PROJECT="${WANDB_PROJECT:-as-v2}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"

# Slurm defaults (used by the sbatch wrappers via `sbatch $(as_slurm_flags N)`).
export AS_NODE="${AS_NODE:-}"
export AS_PARTITION="${AS_PARTITION:-}"
export AS_QOS="${AS_QOS:-}"
export AS_TIME="${AS_TIME:-2-00:00:00}"

mkdir -p "${AS_DATA}" "${AS_RUNS}" "${HF_HOME}" "${UV_CACHE_DIR}" "${TRITON_CACHE_DIR}"

as_slurm_flags() {
    # usage: sbatch $(as_slurm_flags <num_gpus>) script.sbatch ...
    local gpus="$1"
    local flags="--nodes=1 --gpus-per-node=${gpus} -c $((gpus * 8)) --mem=$((gpus * 96))G"
    flags="${flags} --time=${AS_TIME} --requeue --open-mode=append -o ${AS_RUNS}/slurm/%x_%j.out"
    if [ -n "${AS_PARTITION}" ]; then flags="${flags} -p ${AS_PARTITION}"; fi
    if [ -n "${AS_NODE}" ]; then flags="${flags} --nodelist=${AS_NODE}"; fi
    if [ -n "${AS_QOS}" ]; then flags="${flags} -q ${AS_QOS}"; fi
    mkdir -p "${AS_RUNS}/slurm"
    echo "${flags}"
}

# Flags shared by every DeepScaleR arm. These follow the Never Give Up paper's DeepScaleR run
# (experiments/deepscaler/qwen3_4b_deepscaler.sh), moved from the OLMo-core trainer (grpo.py) to grpo_fast.py and
# from 8 to 4 GPUs (2 learners + 2 vLLM engines). Everything an arm does not override is identical across arms.
DEEPSCALER_COMMON_FLAGS=(
    --model_name_or_path Qwen/Qwen3-4B-Base
    --model_revision "${AS_DEEPSCALER_MODEL_REVISION}"
    --chat_template_name qwen_instruct_user_boxed_math
    --dataset_mixer_list "${AS_DEEPSCALER_DATA}/train.parquet" 1.0
    --dataset_mixer_list_splits train
    --dataset_mixer_eval_list "${AS_DEEPSCALER_DATA}/replayed/heldout_hard.parquet" 1.0 "${AS_DATA}/deepscaler/aime_2025.parquet" 1.0
    --dataset_mixer_eval_list_splits train
    --dataset_local_cache_dir "${AS_ROOT}/dataset_cache"
    --max_prompt_token_length 2048
    --response_length 8192
    --pack_length 10240
    --num_samples_per_prompt_rollout 16
    --num_unique_prompts_rollout 8
    --num_mini_batches 1
    --num_epochs 1
    --per_device_train_batch_size 1
    --learning_rate 1e-6
    --lr_scheduler_type constant
    --beta 0.0
    --load_ref_policy False
    --temperature 1.0
    --vllm_top_p 1.0
    --async_steps 4
    --inflight_updates
    --active_sampling
    --clip_higher 0.272
    --truncated_importance_sampling_ratio_cap 2.0
    --max_grad_norm 5.0
    --mask_truncated_completions False
    --non_stop_penalty False
    --apply_verifiable_reward true
    --num_learners_per_node 2
    --vllm_num_engines 2
    --vllm_tensor_parallel_size 1
    --deepspeed_stage 2
    --gradient_checkpointing
    --vllm_enable_prefix_caching
    --eval_pass_at_k 32
    --eval_top_p 0.95
    --local_eval_every 50
    --save_freq 100
    --checkpoint_state_freq 25
    --keep_last_n_checkpoints 2
    --log_train_solve_rate_metrics
    --with_tracking "${AS_WITH_TRACKING}"
    --push_to_hub False
    --try_auto_save_to_beaker False
)
