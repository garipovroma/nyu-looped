#!/bin/bash
# Fixed depth k=1..4 on DAPO-512: 4 answers per problem and depth (seed 0), then 12 more (seed 1).
# The 16 answers per problem are used by the upper bound (03) and the shuffle test (04).
# One array task per shard; k=4 is split in two shards.
source "$(dirname "$0")/env.sh"
COMMON="ALL,DATASET=dapo17k_eval512,OUT_ROOT=$SWEEP_ROOT,MODEL_PATH=$MODEL_PATH"
sbatch --array=0-4 --export="$COMMON,TAG=$SWEEP_TAG,SHARDS=1:1 2:1 3:1 4:2,N_SAMPLES=4,SEED=0" \
    adaptive_depth/eval/run_depth_sweep.slurm
sbatch --array=0-4 --export="$COMMON,TAG=$SWEEP_TAG-seed1,SHARDS=1:1 2:1 3:1 4:2,N_SAMPLES=12,SEED=1" \
    adaptive_depth/eval/run_depth_sweep.slurm
