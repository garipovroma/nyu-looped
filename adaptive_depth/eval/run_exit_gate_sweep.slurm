#!/bin/bash
# Exit-gate q sweep (exit_gate_sweep.py): one array task per shard of problems, 1 GPU each, all qs in one engine.
#   sbatch --array=0-7 --export=ALL,QS="0.1,0.3,0.5,0.7,0.9",NUM_SHARDS=8 adaptive_depth/eval/run_exit_gate_sweep.slurm
# Tasks resume from the last saved chunk when resubmitted. Then:
#   python adaptive_depth/analysis/exit_gate_plot.py $OUT_ROOT/$TAG
# Env: SPLIT (FILE.json:KEY problem filter), K (loops in the engine; K=d with QS=1.0 = fixed depth d), QS, SCHEDULES (e.g. 2to3,3to2,uniform), KEEP_DUPS=1 (all 512 problems), MODES (default real,select), NUM_SHARDS, N_SAMPLES, SEED, CHUNK_SIZE, TAG, DATASET, MAX_NEW_TOKENS, OUT_ROOT, MODEL_PATH, VENV, EAGER=1
# Submit from the repo root (logs/ is relative to it).

#SBATCH --job-name=ouro-exit-gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/exit_gate_%A_%a.out
#SBATCH --error=logs/exit_gate_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail
MAIN_REPO="/path/to/repo"
VENV="${VENV:-$MAIN_REPO/.venv}"
MODEL_PATH="${MODEL_PATH:-$MAIN_REPO/models/Ouro-1.4B-Thinking}"
DATASET="${DATASET:-dapo17k_eval512}"
TAG="${TAG:-ouro1.4b-thinking-base-$DATASET}"
OUT_ROOT="${OUT_ROOT:-/path/to/runs/eval/exit-gate}"
NUM_SHARDS="${NUM_SHARDS:-8}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"

source "$VENV/bin/activate"
mkdir -p logs "$OUT_ROOT/$TAG"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
# The patched Ouro forward must not reuse (or race on) a shared torch.compile cache.
export VLLM_DISABLE_COMPILE_CACHE=1
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

echo "exit gate: qs=$QS shard=$SHARD/$NUM_SHARDS tag=$TAG node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python adaptive_depth/eval/exit_gate_sweep.py \
    --qs "${QS:-}" --switches "${SWITCHES:-}" --schedules "${SCHEDULES:-}" ${KEEP_DUPS:+--keep_train_dups} ${SWITCH_AT:+--switch_at "$SWITCH_AT"} --modes "${MODES:-real,select}" --dataset "$DATASET" --model_path "$MODEL_PATH" --out_dir "$OUT_ROOT/$TAG" \
    --shard "$SHARD" --num_shards "$NUM_SHARDS" --n_samples "${N_SAMPLES:-4}" --seed "${SEED:-0}" \
    ${SPLIT:+--split "$SPLIT"} ${K:+--k "$K"} --chunk_size "${CHUNK_SIZE:-16}" --max_new_tokens "${MAX_NEW_TOKENS:-16384}" ${EAGER:+--enforce_eager}
