#!/bin/bash
# Evaluate trained SciWorld checkpoints on L1 tasks.
# Usage:
#   bash eval_sciworld_l1.sh                        # eval all combinations sequentially
#   bash eval_sciworld_l1.sh <1.5b|3b|7b> <gigpo|grpo> [engine]  # eval one
set -x

ENGINE=${3:-vllm}

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_P2P_DISABLE=1

N_GPUS=4
num_cpus_per_env_worker=0.1
val_data_size=128
tensor_model_parallel_size=1

SUMMARY_DIR="outputs/eval_l0"
mkdir -p "$SUMMARY_DIR"

eval_one() {
    local MODEL_SIZE=$1
    local ALGO=$2

    case $MODEL_SIZE in
        1.5b) GPU_MEM_UTIL=0.8; LOG_PROB_MICRO=64 ;;
        3b)   GPU_MEM_UTIL=0.8; LOG_PROB_MICRO=64 ;;
        7b)   GPU_MEM_UTIL=0.7; LOG_PROB_MICRO=32 ;;
        *) echo "Unknown model_size: $MODEL_SIZE"; exit 1 ;;
    esac

    # Resolve latest checkpoint step
    CKPT_BASE="checkpoints/verl_agent_sciworld/${ALGO}_sciworld_qwen2.5_${MODEL_SIZE}"
    TRACKER_FILE="${CKPT_BASE}/latest_checkpointed_iteration.txt"

    if [ ! -f "$TRACKER_FILE" ]; then
        echo "ERROR: No checkpoint found at ${CKPT_BASE}"
        exit 1
    fi

    STEP=$(cat "$TRACKER_FILE")
    ACTOR_DIR="${CKPT_BASE}/global_step_${STEP}/actor"
    MERGED_DIR="${CKPT_BASE}/global_step_${STEP}/actor_hf"
    LOG_FILE="${SUMMARY_DIR}/${ALGO}_${MODEL_SIZE}_step${STEP}.log"

    echo "==> Evaluating ${ALGO} ${MODEL_SIZE} from global_step_${STEP} on L1"

    # Merge FSDP shards into HuggingFace model (skip if already merged)
    if [ ! -d "$MERGED_DIR" ]; then
        echo "==> Merging FSDP shards to ${MERGED_DIR}"
        python3 scripts/model_merger.py merge \
            --backend fsdp \
            --local_dir "$ACTOR_DIR" \
            --target_dir "$MERGED_DIR"
    else
        echo "==> Merged model already exists at ${MERGED_DIR}, skipping merge"
    fi

    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=$ALGO \
        data.train_files=$HOME/data/verl-agent/text/train.parquet \
        data.val_files=$HOME/data/verl-agent/text/test.parquet \
        data.train_batch_size=16 \
        data.val_batch_size=$val_data_size \
        data.max_prompt_length=7000 \
        data.max_response_length=512 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.return_raw_chat=True \
        "actor_rollout_ref.model.path=$MERGED_DIR" \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=64 \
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
        env.env_name=SciWorld \
        env.seed=0 \
        env.max_steps=30 \
        env.rollout.n=1 \
        env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
        env.sciworld.simplifications_preset=easy \
        env.sciworld.level=L0 \
        trainer.critic_warmup=0 \
        trainer.resume_mode=disable \
        trainer.val_before_train=True \
        trainer.val_only=True \
        trainer.logger=['console'] \
        trainer.project_name='verl_agent_sciworld' \
        trainer.experiment_name="${ALGO}_sciworld_qwen2.5_${MODEL_SIZE}_eval_l1" \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.nnodes=1 \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.total_epochs=1 2>&1 | tee "$LOG_FILE"
}

generate_summary() {
    python3 - <<'PYEOF'
import os, re, glob, math

summary_dir = "outputs/eval_l0"
log_files = sorted(glob.glob(os.path.join(summary_dir, "*.log")))

rows = []
for log_file in log_files:
    name = os.path.basename(log_file).replace(".log", "")
    content = open(log_file).read()

    success_rate = float("nan")
    raw_score    = float("nan")
    test_score   = float("nan")
    task_scores  = {}

    # Primary: parse from step log line (most reliable)
    for line in content.splitlines():
        if "step:0" in line and "val/success_rate" in line:
            m = re.search(r"val/success_rate:([-\d.eE+]+)", line)
            if m: success_rate = float(m.group(1))
            m = re.search(r"val/task_score:([-\d.eE+]+)", line)
            if m: raw_score = float(m.group(1))
            m = re.search(r"val/\w+/test_score:([-\d.eE+]+)", line)
            if m: test_score = float(m.group(1))

    # Fallback: parse np.float64(...) format (handles pprint multiline)
    joined = " ".join(content.split())
    if math.isnan(success_rate):
        for m in re.finditer(r"'val/success_rate':\s*np\.float64\(([-\d.eE+]+)\)", joined):
            success_rate = float(m.group(1))
    if math.isnan(raw_score):
        for m in re.finditer(r"'val/task_score':\s*np\.float64\(([-\d.eE+]+)\)", joined):
            raw_score = float(m.group(1))
    if math.isnan(test_score):
        for m in re.finditer(r"'val/\w+/test_score':\s*np\.float64\(([-\d.eE+]+)\)", joined):
            test_score = float(m.group(1))
    for m in re.finditer(r"'val/task_(\d+)_success_rate':\s*np\.float64\(([-\d.eE+]+)\)", joined):
        task_scores[int(m.group(1))] = float(m.group(2))

    rows.append((name, success_rate, raw_score, test_score, task_scores))

summary_path = os.path.join(summary_dir, "summary.txt")
with open(summary_path, "w") as f:
    f.write("=" * 70 + "\n")
    f.write("SciWorld L1 Evaluation Summary\n")
    f.write("=" * 70 + "\n\n")

    f.write(f"{'Model':<35} {'SuccessRate':>12} {'RawScore':>10} {'TestScore':>10}\n")
    f.write("-" * 70 + "\n")
    for name, sr, rs, ts, _ in rows:
        sr_s = f"{sr:.4f}" if not math.isnan(sr) else "N/A"
        rs_s = f"{rs:.4f}" if not math.isnan(rs) else "N/A"
        ts_s = f"{ts:.4f}" if not math.isnan(ts) else "N/A"
        f.write(f"{name:<35} {sr_s:>12} {rs_s:>10} {ts_s:>10}\n")

    f.write("\n\nPer-task success rates:\n")
    f.write("-" * 70 + "\n")
    for name, _, _, _, task_scores in rows:
        if task_scores:
            f.write(f"\n[{name}]\n")
            for task_id in sorted(task_scores):
                f.write(f"  task_{task_id:>2}: {task_scores[task_id]:.4f}\n")

print(f"Summary written to {summary_path}")
with open(summary_path) as f:
    print(f.read())
PYEOF
}

if [ -n "$1" ] && [ -n "$2" ]; then
    eval_one $1 $2
else
    #eval_one 1.5b gigpo
    #eval_one 1.5b grpo
    #eval_one 3b   gigpo
    #eval_one 3b   grpo
    eval_one 7b   gigpo
    eval_one 7b   grpo
fi

generate_summary