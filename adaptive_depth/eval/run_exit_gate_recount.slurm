#!/bin/bash
# Recount inflated exit-depth counts (exit_gate_recount.py), writes $GATE_DIR/fixed.
#SBATCH --job-name=exitgate-recount
#SBATCH --cpus-per-task=8 --mem=64G --time=03:00:00
#SBATCH --output=logs/exit_gate_recount_%j.out
MAIN=/path/to/repo
source $MAIN/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_DISABLE_COMPILE_CACHE=1
C=${CACHE_ROOT:-/path/to/cache}; export VLLM_CACHE_ROOT=$C/vllm TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/torchinductor
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12"
cd adaptive_depth/eval && python exit_gate_recount.py "$GATE_DIR"
