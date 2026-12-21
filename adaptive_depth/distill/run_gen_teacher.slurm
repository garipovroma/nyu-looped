#!/bin/bash
# Teacher (ouro_impl) trajectories for distillation: one array task per shard, 1 GPU each.
#   sbatch --array=0-7 --export=ALL,SPLIT_KEY=overfit32,N_SAMPLES=32,NUM_SHARDS=8,TAG=overfit32-n32 \
#       adaptive_depth/distill/run_gen_teacher.slurm
# Student (fair_impl) trajectories from a checkpoint: add MODE=real,MODEL_PATH=<step dir>.
# Resubmitting resumes from the saved problems. Submit from the repo root.
#SBATCH --job-name=distill-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/distill_gen_%A_%a.out
#SBATCH --error=logs/distill_gen_%A_%a.err

set -euo pipefail
MAIN_REPO="/path/to/repo"
OUT_ROOT="${OUT_ROOT:-/path/to/runs/distill/gen}"
source "$MAIN_REPO/.venv/bin/activate"
mkdir -p logs "$OUT_ROOT/$TAG"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export VLLM_DISABLE_COMPILE_CACHE=1  # the patched Ouro forward must not reuse a shared torch.compile cache
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

echo "distill gen: split=$SPLIT_KEY shard=${SLURM_ARRAY_TASK_ID:-0}/$NUM_SHARDS tag=$TAG node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python adaptive_depth/distill/gen_teacher.py --split_key "$SPLIT_KEY" \
    --dataset "${DATASET:-dapo17k_eval512}" --split_file "${SPLIT_FILE:-adaptive_depth/distill/splits/dapo480_split.json}" --n_samples "${N_SAMPLES:-32}" \
    --out_dir "$OUT_ROOT/$TAG" --shard "${SLURM_ARRAY_TASK_ID:-0}" --num_shards "$NUM_SHARDS" \
    --chunk_size "${CHUNK_SIZE:-4}" --max_new_tokens "${MAX_NEW_TOKENS:-16384}" \
    --mode "${MODE:-select}" ${MODEL_PATH:+--model_path "$MODEL_PATH"}
