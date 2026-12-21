#!/bin/bash
# Shuffle test: permute the trained policy's pi(k|x) between problems of the same difficulty
# (difficulty = correct answers out of 16 at k=4) or across all problems, 100 times each.
# Also writes the depth shares by difficulty. Run after 03 (it reuses the cached pi(k|x)).
source "$(dirname "$0")/env.sh"
sbatch --cpus-per-task=8 --mem=32G --time=02:00:00 -o logs/shuffle_test_%j.out --wrap "
python adaptive_depth/analysis/shuffle_test.py --runs $POLICY_RUN --out_dir $RUNS/analysis/shuffle_test --n_perm 100 \
    --sweeps $SWEEP_ROOT/$SWEEP_TAG $SWEEP_ROOT/$SWEEP_TAG-seed1 &&
python adaptive_depth/analysis/depth_decisions.py --runs $POLICY_RUN --out_dir $RUNS/analysis/depth_decisions"
