#!/bin/bash
# Scatter check: k=3 everywhere except 1.4% of generated tokens at k=1/2/4, real exit vs select (6 array tasks).
# Submit from the repo root with OUT exported:  sbatch --array=0-5 adaptive_depth/common/run_scatter_check.slurm
#SBATCH --job-name=tokdepth-scatter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/tokdepth_scatter_%A_%a.out
set -uo pipefail
source /path/to/repo/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_DISABLE_COMPILE_CACHE=1
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"
nvidia-smi --query-gpu=name --format=csv,noheader
MODES=("--scatter_depth 1" "--scatter_depth 2" "--scatter_depth 4" "--scatter_depth 1 --select" "--scatter_depth 2 --select" "--scatter_depth 4 --select")
python adaptive_depth/common/forced_depth_acc.py scatter ${MODES[$SLURM_ARRAY_TASK_ID]} --frac ${FRAC:-0.014} --out "$OUT" --k 3
