#!/bin/bash
# Ouro's exit gate on the 80 held-out problems of DAPO-480, fair ("real") vs Ouro-style ("select") exit,
# for 16 thresholds q, plus fixed depth k=1..4 (q=1.0 with K=d).
source "$(dirname "$0")/env.sh"
export QS=0.001,0.003,0.005,0.01,0.02,0.05,0.075,0.09,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5 MODES=real,select
SPLIT=adaptive_depth/distill/splits/dapo480_split.json:heldout
sbatch --array=0-7 --export=ALL,SPLIT=$SPLIT,NUM_SHARDS=8,N_SAMPLES=4,TAG=heldout80-gate,OUT_ROOT=$RUNS/eval/exit-gate \
    adaptive_depth/eval/run_exit_gate_sweep.slurm
export QS=1.0
for K in 1 2 3 4; do
    sbatch --array=0-7 --export=ALL,SPLIT=$SPLIT,K=$K,NUM_SHARDS=8,N_SAMPLES=4,TAG=heldout80-fixed-k$K,\
OUT_ROOT=$RUNS/eval/exit-gate adaptive_depth/eval/run_exit_gate_sweep.slurm
done
