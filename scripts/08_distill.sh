#!/bin/bash
# Distilling Ouro-style exit (teacher) into fair exit (student), gate frozen.
# 1) Teacher trajectories: 32 per problem, q drawn per trajectory from 0.01-0.6, on the 400 training problems of
#    DAPO-480 and 1,600 extra DAPO problems (2,000 in total).
# 2) One pass over the data: 1,000 steps of 64 trajectories; checkpoints at steps 200/400/600/1000 correspond to
#    400/800/1,200/2,000 problems seen. Each checkpoint is evaluated on the 80 held-out problems.
# Usage: bash scripts/08_distill.sh gen     (wait for these jobs)    then    bash scripts/08_distill.sh train
source "$(dirname "$0")/env.sh"
GEN=$RUNS/distill/gen
case "$1" in
gen)
    sbatch --array=0-7 --export=ALL,SPLIT_KEY=train,N_SAMPLES=32,NUM_SHARDS=8,CHUNK_SIZE=16,TAG=train-n32,OUT_ROOT=$GEN \
        adaptive_depth/distill/run_gen_teacher.slurm
    for S in extra_a extra_b extra_c; do
        sbatch --array=0-7 --export=ALL,SPLIT_KEY=$S,SPLIT_FILE=adaptive_depth/distill/splits/dapo17k_extra_split.json,\
DATASET=dapo17k_train,N_SAMPLES=32,NUM_SHARDS=8,CHUNK_SIZE=16,TAG=$S-n32,OUT_ROOT=$GEN adaptive_depth/distill/run_gen_teacher.slurm
    done ;;
train)
    # list values go through the shell environment (sbatch --export splits on commas)
    export TRAJ="$GEN/train-n32/traj*.jsonl,$GEN/extra_a-n32/traj*.jsonl,$GEN/extra_b-n32/traj*.jsonl,$GEN/extra_c-n32/traj*.jsonl"
    export EVAL_QS=0.01,0.05,0.2,0.5
    NAME=scale2000-n32 MAX_STEPS=1000 SAVE_EVERY=100 BATCH=64 LR=1e-6 EVAL_SPLIT=heldout RUN_ROOT=$RUNS/distill/runs \
        sbatch --export=ALL adaptive_depth/distill/run_distill.slurm
    # The extra thresholds (q = 0.001-0.45) for steps 400 and 1000 were evaluated afterwards with
    # adaptive_depth/eval/exit_gate_sweep.py on those checkpoints (MODEL_PATH=<run>/step_N).
    ;;
*) echo "usage: $0 gen|train"; exit 1 ;;
esac
