#!/bin/bash
# Accuracy-vs-compute curves of every policy checkpoint (test-time re-pricing, scored by replay on the
# answers from 01), the random-init control, the fixed-depth line and the leave-one-out upper bound.
# Needs one GPU for the policy forward passes; everything else is CPU.
source "$(dirname "$0")/env.sh"
sbatch --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00 -o logs/policy_curves_%j.out --wrap "
python adaptive_depth/eval/policy_lambda_sweep.py --runs $POLICY_RUN --out_dir $RUNS/analysis/policy_curves \
    --sweeps $SWEEP_ROOT/$SWEEP_TAG $SWEEP_ROOT/$SWEEP_TAG-seed1"
