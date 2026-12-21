#!/bin/bash
# Why fair exit breaks: every answer token runs k=3 except a random 1.4% at depth d in {1,2,4},
# under fair and Ouro-style exit (6 array tasks), plus the all-k=3 baseline.
# 64 DAPO training problems x 4 answers.
source "$(dirname "$0")/env.sh"
OUT=$RUNS/scatter_check
mkdir -p "$OUT"
sbatch --array=0-5 --gres=gpu:1 --export=ALL,OUT=$OUT adaptive_depth/common/run_scatter_check.slurm
sbatch --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=04:00:00 -o logs/scatter_baseline_%j.out --wrap "
python adaptive_depth/common/forced_depth_acc.py plain --k 3 --out $OUT"
