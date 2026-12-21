#!/bin/bash
# GRPO full fine-tuning of Ouro-1.4B-Thinking at a fixed recurrent depth K (Phase 2 control,
# simplest form: one depth, no depth choice, no compute penalty).
#
# Same recipe as run_grpo_math64_fullft.slurm (math64, 8 rollouts x 8 prompts, lr 1e-6, 16k cap,
# 3 epochs); only the depth differs. The verl trainer takes the depth from the model's
# config.json (the --total_ut_steps flag only affects the non-verl path), so the job builds a
# symlinked model folder with total_ut_steps=K and trains from it. Checkpoints keep K.
#
#   sbatch --export=ALL,K=2 adaptive_depth/train/run_grpo_fixed_depth.slurm
#
# Mixed depths (Phase 2 control proper): DEPTH_SCHEDULE="2,3,4" makes the rollouts of each prompt
# cycle through those depths, with rollout, log-probs and updates all at each sample's depth
# (adaptive_depth/common/ouro_depth.py). K then defaults to the largest depth.
#   sbatch --export=ALL,DEPTH_SCHEDULE=2-3-4 adaptive_depth/train/run_grpo_fixed_depth.slurm
# (use "-" or ":" between depths: sbatch --export splits its argument on commas)
#
# Compute penalty (adaptive_depth/common/depth_reward.py): LAMBDA=0.1 gives R = correct - 0.1*k/K;
# PENALTY_MODE=flops charges n_tokens*k instead; NO_STD_NORM=1 turns on Dr. GRPO (use it with LAMBDA).
#   sbatch --export=ALL,DEPTH_SCHEDULE=2-3-4,LAMBDA=0.1,NO_STD_NORM=1 adaptive_depth/train/run_grpo_fixed_depth.slurm
#
# Other overrides: TRAIN_FILE (+ DATA_TAG for the run name), NUM_EPOCHS, NUM_GENERATIONS,
# NUM_PROMPTS_PER_BATCH, MAX_COMPLETION_LENGTH, LR, WARMUP_RATIO, SAVE_STEPS, EVAL_AFTER, EVAL_SETS
# (passed to submit_eval_chain.sh). GPUs/CPUs/memory: sbatch --gres=gpu:N --cpus-per-task --mem.
#
# Learned depth policy (adaptive_depth/common/depth_policy.py): DEPTH_POLICY=1-2-3-4 samples each
# rollout's depth from q(k|x) and trains q with REINFORCE on the group advantages. It needs prompt
# features (DEPTH_POLICY_FEATURES, extract_features.py outputs) and the JSONL files they were computed
# from (DEPTH_POLICY_PROBLEMS); separate several files with ":". TOP_P sets rollout top_p (default 1.0). FREEZE_LM=1 trains only the head
# (no log-prob passes, no actor update, checkpoints = the head). DEPTH_POLICY_LR, DEPTH_POLICY_BIAS_LR, DEPTH_POLICY_ENTROPY.
# DEPTH_POLICY_RAW=1: raw hidden states (no centering/scaling) and a bias-free head (depth_policy.py).
# DEPTH_POLICY_JOINT=1 (with FREEZE_LM=0): train the LM too, on correctness with a baseline per (prompt, depth);
# the head keeps the compute-penalized reward (grpo_train.py --depth_policy_joint).
# PPO_MINI_BATCH=N: N prompts per LM update (default: one update per step).
# DEPTH_POLICY_MODEL=<Ouro path>: the depth policy is that model at DEPTH_POLICY_MODEL_LOOPS loops (default 1) plus a
# linear layer, all trained (depth_policy_model.py); no precomputed features needed. SHUFFLE_ROLLOUTS=1 spreads
# rollouts randomly over the vLLM workers.
#   sbatch --export=ALL,DEPTH_POLICY=1-2-3-4,FREEZE_LM=1,LAMBDA=2,PENALTY_MODE=flops,NO_STD_NORM=1,\
#     DEPTH_POLICY_FEATURES=feat.npz,DEPTH_POLICY_PROBLEMS=train.jsonl adaptive_depth/train/run_grpo_fixed_depth.slurm
# REPO_DIR runs the code of another checkout (a worktree); model weights and the venv always come
# from the main checkout.
#
# W&B: uses WANDB_API_KEY if set, otherwise the credentials in ~/.netrc. The run id is fixed
# (WANDB_RUN_ID) so the depth eval can add its report to the same run.
#
# After training, adaptive_depth/eval/submit_eval_chain.sh evaluates every saved checkpoint
# (and the base model) at k = 2, 3, 4 and logs a table and plots to this W&B run.
# Set EVAL_AFTER=0 to skip.

#SBATCH --job-name=ouro-grpo-fixed-depth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --time=06:00:00
#SBATCH --output=logs/grpo_fixed_depth_%j.out
#SBATCH --error=logs/grpo_fixed_depth_%j.err
# Preempted or node-failed jobs go back in the queue; the requeued job keeps its job id, so it
# reuses OUTDIR and resumes from the latest checkpoint (--resume_mode auto) and the same W&B run.
#SBATCH --requeue
# Append instead of truncating the log when the job restarts after a requeue.
#SBATCH --open-mode=append

set -euo pipefail

# sbatch --export splits on commas, so the schedule may also be written 2-3-4 or 2:3:4.
DEPTH_SCHEDULE="$(echo "${DEPTH_SCHEDULE:-}" | tr ':-' ',,')"
DEPTH_POLICY="$(echo "${DEPTH_POLICY:-}" | tr ':-' ',,')"
FREEZE_LM="${FREEZE_LM:-0}"
if [[ -n "$DEPTH_POLICY" ]]; then
    K="${K:-$(echo "$DEPTH_POLICY" | tr ',' '\n' | sort -n | tail -1)}"
    DEPTH_TAG="policy$(echo "$DEPTH_POLICY" | tr ',' '-')"
    [[ "$FREEZE_LM" == 1 ]] && DEPTH_TAG="${DEPTH_TAG}-headonly"
    if [[ -z "${DEPTH_POLICY_MODEL:-}" ]]; then  # the linear head reads precomputed features
        : "${DEPTH_POLICY_FEATURES:?DEPTH_POLICY needs DEPTH_POLICY_FEATURES}"
        : "${DEPTH_POLICY_PROBLEMS:?DEPTH_POLICY needs DEPTH_POLICY_PROBLEMS}"
    else
        DEPTH_TAG="${DEPTH_TAG}-model${DEPTH_POLICY_MODEL_LOOPS:-1}loop"
    fi
elif [[ -n "$DEPTH_SCHEDULE" ]]; then
    K="${K:-$(echo "$DEPTH_SCHEDULE" | tr ',' '\n' | sort -n | tail -1)}"
    DEPTH_TAG="mixed$(echo "$DEPTH_SCHEDULE" | tr ',' '-')"
else
    K="${K:?Set K (fixed depth) or DEPTH_SCHEDULE (per-sample depths)}"
    DEPTH_TAG="k$K"
fi
MAIN_REPO="/path/to/repo"
REPO_DIR="${REPO_DIR:-$MAIN_REPO}"
VENV_DIR="$MAIN_REPO/.venv"
BASE_MODEL="${BASE_MODEL:-$MAIN_REPO/models/Ouro-1.4B-Thinking}"
TRAIN_FILE="${TRAIN_FILE:-$MAIN_REPO/math64/train64.jsonl}"
DATA_TAG="${DATA_TAG:-math64}"
RUN_ROOT="${RUN_ROOT:-/path/to/runs/train/fixed-depth-control}"

N_GPUS="${N_GPUS:-${SLURM_GPUS_ON_NODE:-2}}"
NUM_PROMPTS_PER_BATCH="${NUM_PROMPTS_PER_BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-16384}"
MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-$((1024 + MAX_COMPLETION_LENGTH))}"
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.35}"
SAVE_STEPS="${SAVE_STEPS:-12}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
LR="${LR:-1e-6}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
LAMBDA="${LAMBDA:-0}"
PENALTY_MODE="${PENALTY_MODE:-loops}"
NO_STD_NORM="${NO_STD_NORM:-0}"
if [[ "$LAMBDA" != 0 ]]; then DEPTH_TAG="${DEPTH_TAG}-lam${LAMBDA}-${PENALTY_MODE}"; fi
[[ "$NO_STD_NORM" == 1 ]] && DEPTH_TAG="${DEPTH_TAG}-drgrpo"
# OUTDIR may be set to continue an earlier run after a timeout (resume_mode auto picks it up).
OUTDIR="${OUTDIR:-$RUN_ROOT/grpo_${DATA_TAG}_${DEPTH_TAG}_${SLURM_JOB_ID}}"

if [[ -z "${WANDB_API_KEY:-}" ]] && ! grep -q "api.wandb.ai" "$HOME/.netrc" 2>/dev/null; then
    echo "ERROR: no W&B credentials (WANDB_API_KEY or ~/.netrc)." >&2
    exit 1
fi

cd "$REPO_DIR"
source "$VENV_DIR/bin/activate"
mkdir -p logs "$OUTDIR"

# Model folder at depth K: symlinks to the base model, config.json with total_ut_steps=K.
MODEL_PATH=$(python -c "
import sys; sys.path.insert(0, 'adaptive_depth/eval')
from common import make_depth_model_dir
print(make_depth_model_dir('$BASE_MODEL', $K, '$OUTDIR'))")
python -c "import json; c = json.load(open('$MODEL_PATH/config.json')); assert c['total_ut_steps'] == $K, c['total_ut_steps']"

# Some nodes also set the AMD variables (ROCR/HIP_VISIBLE_DEVICES) next to CUDA_VISIBLE_DEVICES,
# and verl's workers refuse to start when both are set.
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# A 16k-token rollout keeps each worker busy in vLLM for ~20 min; PyTorch's NCCL watchdog
# heartbeat monitor (default 480 s) then decides the watchdog is stuck and aborts the process.
# Turn the monitor off (the collective timeout itself is --nccl_timeout, 2 h).
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-0}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-7200}"
export VLLM_NO_USAGE_STATS=1
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torchinductor}"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

export WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-ouro-math-grpo}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-grpo-${DATA_TAG}-${DEPTH_TAG}-${SLURM_JOB_ID}}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-grpo-${DATA_TAG}-${DEPTH_TAG}-${SLURM_JOB_ID}}"
# The depth patch changes vLLM's Ouro forward; don't reuse compiled graphs of the unpatched model.
[[ -n "$DEPTH_SCHEDULE$DEPTH_POLICY" ]] && export VLLM_DISABLE_COMPILE_CACHE=1
export WANDB_RESUME=allow
export GRPO_OUTPUT_DIR="$OUTDIR"

# Ray keeps worker logs in the job's private /tmp; copy them next to the run on any exit so a
# crashed worker's real error survives the job.
trap 'mkdir -p "$OUTDIR/ray_logs" && cp -r "${TMPDIR:-/tmp}"/ray/session_latest/logs/. "$OUTDIR/ray_logs/" 2>/dev/null; dmesg 2>/dev/null | tail -50 > "$OUTDIR/ray_logs/dmesg_tail.txt" || true' EXIT

echo "GRPO depth=${DEPTH_POLICY:+policy over }${DEPTH_POLICY:-${DEPTH_SCHEDULE:-$K}} (model total_ut_steps=$K): model=$MODEL_PATH out=$OUTDIR gpus=$N_GPUS node=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"

python grpo_experiments/grpo_train.py \
    --model_path "$MODEL_PATH" \
    --train_file "$TRAIN_FILE" \
    --output_dir "$OUTDIR" \
    --n_gpus "$N_GPUS" \
    --nnodes 1 \
    --total_ut_steps "$K" \
    --resume_mode auto \
    --no_lora \
    --no_sft_checkpoint \
    --beta 0.001 \
    --num_generations "$NUM_GENERATIONS" \
    --num_prompts_per_batch "$NUM_PROMPTS_PER_BATCH" \
    --temperature 1.0 \
    --top_p "${TOP_P:-1.0}" \
    --learning_rate "$LR" \
    --weight_decay 0.1 \
    --max_grad_norm 0.1 \
    --warmup_ratio "$WARMUP_RATIO" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --ppo_max_token_len "$MAX_TOKEN_LEN" \
    --log_prob_max_token_len "$MAX_TOKEN_LEN" \
    --max_prompt_length 1024 \
    --max_completion_length "$MAX_COMPLETION_LENGTH" \
    --num_train_epochs "$NUM_EPOCHS" \
    --save_steps "$SAVE_STEPS" \
    --no_validation \
    --vllm_gpu_memory_utilization "$VLLM_GPU_MEM" \
    --vllm_tensor_parallel_size 1 \
    --dataloader_num_workers 4 \
    --seed 42 \
    --wandb_project "$WANDB_PROJECT" \
    ${DEPTH_SCHEDULE:+--ut_depth_schedule "$DEPTH_SCHEDULE"} \
    --compute_penalty_lambda "$LAMBDA" \
    --compute_penalty "$PENALTY_MODE" \
    $([[ "$NO_STD_NORM" == 1 ]] && echo --no_std_norm) \
    ${DEPTH_POLICY:+--depth_policy_depths "$DEPTH_POLICY"} \
    ${DEPTH_POLICY_FEATURES:+--depth_policy_features "$(echo "${DEPTH_POLICY_FEATURES:-}" | tr ':' ',')"} \
    ${DEPTH_POLICY_PROBLEMS:+--depth_policy_problems "$(echo "${DEPTH_POLICY_PROBLEMS:-}" | tr ':' ',')"} \
    ${DEPTH_POLICY_MODEL:+--depth_policy_model "$DEPTH_POLICY_MODEL"} \
    ${DEPTH_POLICY_MODEL_LOOPS:+--depth_policy_model_loops "$DEPTH_POLICY_MODEL_LOOPS"} \
    $([[ "${SHUFFLE_ROLLOUTS:-0}" == 1 ]] && echo --shuffle_rollouts) \
    ${DEPTH_POLICY_LR:+--depth_policy_lr "$DEPTH_POLICY_LR"} \
    ${DEPTH_POLICY_BIAS_LR:+--depth_policy_bias_lr "$DEPTH_POLICY_BIAS_LR"} \
    ${DEPTH_POLICY_ENTROPY:+--depth_policy_entropy "$DEPTH_POLICY_ENTROPY"} \
    ${DEPTH_POLICY_RAW:+--depth_policy_raw_features} \
    ${DEPTH_POLICY_JOINT:+--depth_policy_joint} \
    ${PPO_MINI_BATCH:+--ppo_mini_batch_size "$PPO_MINI_BATCH"} \
    $([[ "$FREEZE_LM" == 1 ]] && echo --freeze_lm)

echo "Training finished: $OUTDIR"

# With a frozen LM there are no LM checkpoints to evaluate.
if [[ "${EVAL_AFTER:-$([[ "$FREEZE_LM" == 1 ]] && echo 0 || echo 1)}" == 1 ]]; then
    bash adaptive_depth/eval/submit_eval_chain.sh "$OUTDIR" "$WANDB_RUN_ID"
fi
