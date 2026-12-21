#!/bin/bash
# Per-problem depth policy trained with RL (lambda = 2), frozen generator, 250 steps of
# 64 prompts x 16 sampled depths. Checkpoints: $POLICY_RUN/depth_policy/step_*.pt (every 10 steps).
# The run was done on 8 GPUs; it was resumed once from a checkpoint (set RESUME_FROM to do the same).
source "$(dirname "$0")/env.sh"
sbatch --gres=gpu:8 --time=48:00:00 --export=ALL,OUTDIR=$POLICY_RUN,BASE_MODEL=$MODEL_PATH,\
TRAIN_FILE=$DATA_DIR/dapo17k_train.jsonl,FREEZE_LM=1,DEPTH_POLICY=1-2-3-4,DEPTH_POLICY_MODEL=$MODEL_PATH,\
DEPTH_POLICY_MODEL_LOOPS=1,DEPTH_POLICY_LR=3e-7,DEPTH_POLICY_ENTROPY=0.05,LAMBDA=2.0,PENALTY_MODE=flops,\
NO_STD_NORM=1,TOP_P=0.7,SHUFFLE_ROLLOUTS=1,NUM_GENERATIONS=16,NUM_PROMPTS_PER_BATCH=64,NUM_EPOCHS=1,\
SAVE_STEPS=10,EVAL_AFTER=0 \
    adaptive_depth/train/run_grpo_fixed_depth.slurm
