#!/usr/bin/env bash
# CGPR (Confidence-Guided Policy Refinement) | Qwen2.5-Coder-7B-Instruct | FSDP | 2x A100 80GB
#
# Hyperparameters follow Appendix A of the paper (Tables 2-4):
#   G=8, 8 prompts x 8 trajectories = 64 trajectories per step, per-device micro batch 4, grad accumulation 8,
#   AdamW lr 5e-6 cosine + 100 warmup steps, grad clip 1.0, KL 0.01, clip 0.2, 4 update epochs per batch,
#   8000 training steps, bf16; refinement budget 16, depth 5, branching 4, tau_group 1e-4, tau_var 1e-3, C=2.
#
# Knobs:
#   MODE            train | eval                                      (default: train)
#   METHOD          cgpr | grpo | resample (resample = DAPO-style filter-and-resample baseline;
#                   all three use the same pipeline and log the same cgpr/* zero-group metrics) (default: cgpr)
#   ALLOCATION      ucb | random | best | worst (Section 5.4 ablation) (default: ucb)
#   EXPANSIONS_PER_ROUND  CGPR nodes per group per generation round (16/4 = 4 rounds per step)   (default: 4)
#   MODEL_PATH      base model or merged HF checkpoint for MODE=eval   (default: Qwen/Qwen2.5-Coder-7B-Instruct)
#   DATA_DIR        output dir of examples/data_preprocess/cgpr_code.py (default: ~/data/cgpr)
#   SEED            data shuffle seed (paper: 42 123 456 789 999)     (default: 42)
#   EVAL_N / EVAL_TEMPERATURE   samples per problem / temperature for MODE=eval (pass@1: 1 / 0.2, pass@10: 10+ / 0.8)
#
# Weights & Biases: run `wandb login` once (or export WANDB_API_KEY). Optional: WANDB_ENTITY, WANDB_RUN_GROUP,
# WANDB_TAGS (comma separated). Runs go to project $PROJECT_NAME; zero-group curves are logged as cgpr/*.
#
# Data:  python3 examples/data_preprocess/cgpr_code.py --local_save_dir ~/data/cgpr
# Run from the verl repo root.

set -xeuo pipefail

########################### user-adjustable ###########################
MODE=${MODE:-train}
METHOD=${METHOD:-cgpr}
ALLOCATION=${ALLOCATION:-ucb}
EXPANSIONS_PER_ROUND=${EXPANSIONS_PER_ROUND:-4}
INFER_BACKEND=${INFER_BACKEND:-vllm}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct}
DATA_DIR=${DATA_DIR:-$HOME/data/cgpr}
SEED=${SEED:-42}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-2}

# Paper: 8 prompts x G=8 = 64 trajectories, per-device batch 4, grad accumulation 8 on 2 GPUs.
train_batch_size=${TRAIN_BATCH_SIZE:-8}
rollout_n=${ROLLOUT_N:-8}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-8}
ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU:-4}
ppo_epochs=${PPO_EPOCHS:-4}
total_training_steps=${TOTAL_TRAINING_STEPS:-8000}

actor_lr=${ACTOR_LR:-5e-6}
lr_warmup_steps=${LR_WARMUP_STEPS:-100}
kl_loss_coef=${KL_LOSS_COEF:-0.01}
clip_ratio=${CLIP_RATIO:-0.2}

# Problems longer than max_prompt_length are filtered out. Refinement prompts append the parent program
# (<= 6000 chars) and its feedback (<= 2000 chars), so the rollout prompt window is larger.
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
rollout_prompt_length=${ROLLOUT_PROMPT_LENGTH:-4096}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}

rollout_tp=${ROLLOUT_TP:-1}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.5}
# Paper: 64 parallel execution environments. Each reward worker needs a CPU core.
reward_workers=${REWARD_WORKERS:-64}
actor_optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD:-True}

EVAL_N=${EVAL_N:-1}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0.2}

save_freq=${SAVE_FREQ:-500}
test_freq=${TEST_FREQ:-500}

PROJECT_NAME=${PROJECT_NAME:-cgpr_code}
MODEL_TAG=${MODEL_TAG:-$(basename "${MODEL_PATH}" | tr '[:upper:].-' '[:lower:]__')}
if [ "${METHOD}" = cgpr ]; then algo=cgpr_${ALLOCATION}; else algo=${METHOD}; fi
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${MODEL_TAG}_${algo}_seed${SEED}_$(date +%Y%m%d_%H%M)}
WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-${MODEL_TAG}_${algo}}
WANDB_TAGS=${WANDB_TAGS:-method:${METHOD},allocation:${ALLOCATION},model:${MODEL_TAG},seed:${SEED}}
########################### end user-adjustable ###########################

REPO_ROOT=$(pwd)
CGPR_CONFIG_DIR="${REPO_ROOT}/verl/experimental/cgpr/config"

case "${MODE}" in
    train)
        VAL_FILES="['${DATA_DIR}/val.parquet']"
        VAL_EXTRA=(
            actor_rollout_ref.rollout.val_kwargs.n=1
            actor_rollout_ref.rollout.val_kwargs.temperature=0.2
        )
        ;;
    eval)
        VAL_FILES="['${DATA_DIR}/eval_humanevalplus.parquet', '${DATA_DIR}/eval_mbppplus.parquet', '${DATA_DIR}/eval_apps_intro.parquet', '${DATA_DIR}/eval_codeforces.parquet']"
        VAL_EXTRA=(
            actor_rollout_ref.rollout.val_kwargs.n=${EVAL_N}
            actor_rollout_ref.rollout.val_kwargs.temperature=${EVAL_TEMPERATURE}
            trainer.val_only=True
            trainer.val_before_train=True
        )
        ;;
    *)
        echo "MODE must be train or eval, got: ${MODE}" >&2
        exit 1
        ;;
esac

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.norm_adv_by_std_in_grpo=True
    data.train_files="['${DATA_DIR}/train.parquet']"
    data.val_files="${VAL_FILES}"
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.seed=${SEED}
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine
    actor_rollout_ref.actor.optim.lr_warmup_steps=${lr_warmup_steps}
    actor_rollout_ref.actor.optim.min_lr_ratio=0.0
    actor_rollout_ref.actor.optim.betas='[0.9,0.999]'
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu}
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.ppo_epochs=${ppo_epochs}
    actor_rollout_ref.actor.clip_ratio=${clip_ratio}
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${actor_optimizer_offload}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.prompt_length=${rollout_prompt_length}
    actor_rollout_ref.rollout.response_length=${max_response_length}
    actor_rollout_ref.rollout.max_model_len=$((rollout_prompt_length + max_response_length))
    actor_rollout_ref.rollout.max_num_batched_tokens=$((rollout_prompt_length + max_response_length))
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.ref.fsdp_config.param_offload=True
)

REWARD=(
    reward.num_workers=${reward_workers}
    reward.custom_reward_function.path="${REPO_ROOT}/custom_reward.py"
    reward.custom_reward_function.name=compute_score
)

CGPR=(
    cgpr.mode=${METHOD}
    cgpr.allocation=${ALLOCATION}
    cgpr.expansions_per_round=${EXPANSIONS_PER_ROUND}
    cgpr.seed=${SEED}
)

# The W&B run is created inside the Ray TaskRunner process: forward the W&B settings explicitly.
# (Credentials are not forwarded through the config, which is uploaded to W&B: use `wandb login`.)
WANDB_ENV=(
    "++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_RUN_GROUP=\"${WANDB_RUN_GROUP}\""
    "++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_TAGS=\"${WANDB_TAGS}\""
)
if [ -n "${WANDB_ENTITY:-}" ]; then
    WANDB_ENV+=("++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_ENTITY=\"${WANDB_ENTITY}\"")
fi

TRAINER=(
    trainer.balance_batch=True
    trainer.logger='["console","wandb"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${save_freq}
    trainer.max_actor_ckpt_to_keep=2
    trainer.test_freq=${test_freq}
    trainer.total_training_steps=${total_training_steps}
    trainer.total_epochs=1000
)

########################### launch ###########################
# Same uv launcher as the other GPU examples (set VERL_USE_UV=0 for system python).
LAUNCH=(python3)
RAY=(ray_kwargs.ray_init.runtime_env.py_executable=null)
if [ "${VERL_USE_UV:-1}" != 0 ] && { [ "${INFER_BACKEND}" = vllm ] || [ "${INFER_BACKEND}" = sglang ]; }; then
    LAUNCH=(uv run --frozen --all-packages --extra "${INFER_BACKEND}" --extra fsdp python3)
    RAY=(ray_kwargs.ray_init.runtime_env.py_executable="uv -v run --frozen --all-packages --extra ${INFER_BACKEND} --extra fsdp")
fi
"${LAUNCH[@]}" -m verl.trainer.main_ppo \
    --config-path="${CGPR_CONFIG_DIR}" \
    --config-name=cgpr_trainer \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${REWARD[@]}" \
    "${CGPR[@]}" \
    "${TRAINER[@]}" \
    "${VAL_EXTRA[@]}" \
    "${WANDB_ENV[@]}" \
    "${RAY[@]}" \
    "$@"
