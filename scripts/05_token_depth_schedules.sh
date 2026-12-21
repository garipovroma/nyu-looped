#!/bin/bash
# Per-token depth schedules on DAPO-512, fair and Ouro-style exit:
#   3to2 = k=3 for the first 4096 answer tokens, then k=2;  2to3 = the reverse;
#   uniform = each token's depth drawn uniformly from {1,2,3,4}.
source "$(dirname "$0")/env.sh"
# sbatch --export splits on commas, so list values are exported in the shell
export SCHEDULES=3to2,2to3,uniform QS= MODES=real,select
sbatch --array=0-7 --export=ALL,KEEP_DUPS=1,NUM_SHARDS=8,N_SAMPLES=4,TAG=dapo512-sched,OUT_ROOT=$RUNS/eval/exit-gate \
    adaptive_depth/eval/run_exit_gate_sweep.slurm
