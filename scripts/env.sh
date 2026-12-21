# Shared settings for the experiment scripts. Edit these paths, then run any script from the repo root:
#   bash scripts/01_fixed_depth.sh
# Submitting needs a Slurm cluster; add your account/partition with SBATCH_ACCOUNT / SBATCH_PARTITION if needed.
export REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export MODEL_PATH="${MODEL_PATH:-/path/to/models/Ouro-1.4B-Thinking}"
export DATA_DIR="${DATA_DIR:-/path/to/data}"
export RUNS="${RUNS:-/path/to/runs}"
export CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export HF_HOME="${HF_HOME:-/path/to/hf_cache}"

# Base-model answers on DAPO-512 (written by 01, read by 03 and 04)
export SWEEP_ROOT="$RUNS/eval/depth-sweep"
export SWEEP_TAG="ouro1.4b-thinking-base-dapo17k-eval512"
# Depth-policy RL run (written by 02, read by 03 and 04)
export POLICY_RUN="$RUNS/train/depth-policy-lam2"

cd "$REPO_DIR"
mkdir -p logs
