#!/bin/bash
# Fixed-depth sweep on a math dataset: one array task per (depth k, shard of problems), 1 GPU each.
#
# SHARDS lists "k:number_of_shards". vLLM keeps a KV cache per loop, so deep runs fit fewer
# sequences per GPU and cost grows faster than k; give them more shards so tasks finish
# in similar time. The array size must equal the total shard count (the script checks).
#
# Full sweep (default SHARDS = 1:1 2:1 3:1 4:2 6:3 8:4 -> 12 tasks):
#   sbatch --array=0-11 adaptive_depth/eval/run_depth_sweep.slurm
# Pilot on 50 problems, k = 1 and 4:
#   sbatch --array=0-1 --time=02:00:00 --export=ALL,SHARDS="1:1 4:1",LIMIT=50,TAG=pilot50 adaptive_depth/eval/run_depth_sweep.slurm
# AIME (60 problems x 16 samples, 32k cap) and OlympiadBench (674 x 4, 16k) at k = 2-4:
#   sbatch --array=0-17 --time=06:00:00 --export=ALL,DATASET=aime,SHARDS="2:4 3:6 4:8",N_SAMPLES=16,MAX_NEW_TOKENS=32768,CHUNK_SIZE=4 adaptive_depth/eval/run_depth_sweep.slurm
#   sbatch --array=0-6 --export=ALL,DATASET=olympiadbench,SHARDS="2:2 3:2 4:3" adaptive_depth/eval/run_depth_sweep.slurm
# A task that hits the time limit resumes from its last saved chunk when resubmitted.
# Then:
#   python adaptive_depth/eval/analyze.py $OUT_ROOT/$TAG
#
# Env overrides: DATASET, SHARDS, CHUNK_SIZE, TAG, LIMIT, MODEL_PATH, RUN, N_SAMPLES, MAX_NEW_TOKENS, SEED, VENV,
# DEPTH_POLICY_CKPT (+ DEPTH_POLICY_FEATURES, DEPTH_POLICY_PROBLEMS; ":"-separated) runs each problem at the
# learned depth head's greedy depth (use SHARDS "4:N": the engine is built with the largest depth);
# DEPTH_MAP=<json {unique_id: k}> does the same with precomputed depths (replay_depth_policy.py --depth_map_out),
# OUT_ROOT, REPO_DIR (a worktree; its model weights are not in git, so MODEL_PATH still points to the main checkout).
# Submit from the repo root (logs/ is relative to it).

#SBATCH --job-name=ouro-depth-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/depth_sweep_%A_%a.out
#SBATCH --error=logs/depth_sweep_%A_%a.err
# Preempted or node-failed tasks go back in the queue and resume from their last saved chunk.
#SBATCH --requeue
# Append instead of truncating the log when the job restarts after a requeue.
#SBATCH --open-mode=append

set -euo pipefail

MAIN_REPO="/path/to/repo"
REPO_DIR="${REPO_DIR:-$MAIN_REPO}"
VENV="${VENV:-$MAIN_REPO/.venv}"
MODEL_PATH="${MODEL_PATH:-$MAIN_REPO/models/Ouro-1.4B-Thinking}"
RUN="${RUN:-base}"
DATASET="${DATASET:-math500}"
# MATH-500 keeps the original tag; other datasets get a suffix.
if [[ "$DATASET" == math500 ]]; then TAG="${TAG:-ouro1.4b-thinking-$RUN}"; else TAG="${TAG:-ouro1.4b-thinking-$RUN-$DATASET}"; fi
OUT_ROOT="${OUT_ROOT:-/path/to/runs/eval/depth-sweep}"
N_SAMPLES="${N_SAMPLES:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
CHUNK_SIZE="${CHUNK_SIZE:-16}"
# Sampling seed; a different seed gives new samples for problems that were already swept.
SEED="${SEED:-0}"

TASKS=()
for spec in ${SHARDS:-1:1 2:1 3:1 4:2 6:3 8:4}; do
    k="${spec%%:*}"; n="${spec##*:}"
    for ((s = 0; s < n; s++)); do TASKS+=("$k:$s:$n"); done
done
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID >= ${#TASKS[@]} )); then
    echo "Array index $TASK_ID out of range: SHARDS gives ${#TASKS[@]} tasks (use --array=0-$((${#TASKS[@]} - 1)))" >&2
    exit 1
fi
IFS=: read -r K SHARD NUM_SHARDS <<< "${TASKS[$TASK_ID]}"
OUT_DIR="$OUT_ROOT/$TAG/k$K"

cd "$REPO_DIR"
mkdir -p logs "$OUT_DIR"
source "$VENV/bin/activate"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# $HOME has a 30k file quota; keep compile caches off it.
export VLLM_NO_USAGE_STATS=1
# The depth-policy mode patches vLLM's Ouro forward; parallel shards then race on the shared
# torch.compile cache (AssertionError: CacheInfo). Don't reuse compiled graphs there.
[[ -n "${DEPTH_POLICY_CKPT:-}${DEPTH_MAP:-}" ]] && export VLLM_DISABLE_COMPILE_CACHE=1
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torchinductor}"
# System Python 3.12 has no Python.h on Torch nodes; Triton needs it to build a helper.
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

echo "depth sweep: dataset=$DATASET k=$K shard=$SHARD/$NUM_SHARDS tag=$TAG model=$MODEL_PATH out=$OUT_DIR limit=${LIMIT:-all} node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python adaptive_depth/eval/depth_sweep.py \
    --k "$K" \
    --dataset "$DATASET" \
    --model_path "$MODEL_PATH" \
    --run "$RUN" \
    --out_dir "$OUT_DIR" \
    --shard "$SHARD" \
    --num_shards "$NUM_SHARDS" \
    --n_samples "$N_SAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --chunk_size "$CHUNK_SIZE" \
    --seed "$SEED" \
    ${DEPTH_POLICY_CKPT:+--depth_policy "$DEPTH_POLICY_CKPT"} \
    ${DEPTH_POLICY_CKPT:+--depth_policy_features "$(echo "${DEPTH_POLICY_FEATURES:-}" | tr ':' ',')"} \
    ${DEPTH_POLICY_CKPT:+--depth_policy_problems "$(echo "${DEPTH_POLICY_PROBLEMS:-}" | tr ':' ',')"} \
    ${DEPTH_MAP:+--depth_map "$DEPTH_MAP"} \
    ${LIMIT:+--limit "$LIMIT"}
