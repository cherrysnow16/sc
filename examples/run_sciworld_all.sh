#!/bin/bash
# Usage:
#   bash run_sciworld_all.sh                    # run all 6 experiments sequentially
#   bash run_sciworld_all.sh <1.5b|3b|7b> <gigpo|grpo> [engine]  # run one
set -x

ENGINE=${3:-vllm}

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_P2P_DISABLE=1

N_GPUS=4
num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8
mode="mean_norm"
ppo_mini_batch_size=256
tensor_model_parallel_size=1

# Data prep
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $((val_data_size * 2))

run_one() {
    local MODEL_SIZE=$1
    local ALGO=$2

    case $MODEL_SIZE in
        1.5b) MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"; GPU_MEM_UTIL=0.8; PPO_MICRO=64; LOG_PROB_MICRO=64 ;;
        3b)   MODEL_PATH="Qwen/Qwen2.5-3B-Instruct";   GPU_MEM_UTIL=0.8; PPO_MICRO=64; LOG_PROB_MICRO=64 ;;
        7b)   MODEL_PATH="Qwen/Qwen2.5-7B-Instruct";   GPU_MEM_UTIL=0.7; PPO_MICRO=32; LOG_PROB_MICRO=32 ;;
        *) echo "Unknown model_size: $MODEL_SIZE"; exit 1 ;; 
    esac

    case $ALGO in
        gigpo) EXTRA_ALGO_ARGS="++algorithm.gigpo.step_advantage_w=1.0 ++algorithm.gigpo.mode=$mode" ;;
        grpo)  EXTRA_ALGO_ARGS="" ;;
        *) echo "Unknown algo: $ALGO"; exit 1 ;;
    esac

    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=$ALGO \
        data.train_files=$HOME/data/verl-agent/text/train.parquet \
        data.val_files=$HOME/data/verl-agent/text/test.parquet \
        data.train_batch_size=$train_data_size \
        data.val_batch_size=$val_data_size \
        data.max_prompt_length=7000 \
        data.max_response_length=512 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.return_raw_chat=True \
        "actor_rollout_ref.model.path=$MODEL_PATH" \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.01 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO \
        actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
        actor_rollout_ref.rollout.name=$ENGINE \
        actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM_UTIL \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.use_invalid_action_penalty=True \
        actor_rollout_ref.actor.invalid_action_penalty_coef=0.5 \
        algorithm.use_kl_in_reward=False \
        algorithm.gamma=0.95 \
        $EXTRA_ALGO_ARGS \
        env.env_name=SciWorld \
        env.seed=0 \
        env.max_steps=30 \
        env.rollout.n=$group_size \
        env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
        env.sciworld.simplifications_preset=easy \
        trainer.critic_warmup=0 \
        trainer.resume_mode=auto \
        trainer.logger=['console','wandb'] \
        trainer.project_name='verl_agent_sciworld' \
        trainer.experiment_name="${ALGO}_sciworld_qwen2.5_${MODEL_SIZE}" \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.nnodes=1 \
        trainer.save_freq=34 \
        trainer.test_freq=5 \
        trainer.total_epochs=100 \
        trainer.val_before_train=True
}

if [ -n "$1" ] && [ -n "$2" ]; then
    # run single experiment
    run_one $1 $2
else
    # run all 6 sequentially
    #run_one 1.5b gigpo
    #run_one 1.5b grpo
    #run_one 7b   gigpo
    run_one 7b   grpo
    run_one 3b   gigpo
    run_one 3b   grpo
fi
