#!/bin/bash
# ouro -> fair distillation, one 8-GPU job. Eval = fair_impl (exit_mode real) at EVAL_QS, N_EVAL answers per
# problem on the problems of EVAL_SPLIT; at step 0 (base model) and the last step also ouro_impl (select) and
# q=1 (= fixed k=4) as references / regression check.
#   EVAL_WATCH=0 (default): train on all 8 GPUs, then eval step 0 and the last step on all 8.
#   EVAL_WATCH=1: train on GPUs 0-3, eval each checkpoint step_N on GPUs 4-7 while training runs.
#   NAME=overfit32-n32 TRAJ='<gen dir>/traj*.jsonl' EVAL_SPLIT=overfit32 MAX_STEPS=400 \
#       sbatch --export=ALL adaptive_depth/distill/run_distill.slurm
# Student-trajectory mix: INIT=<student init ckpt> TRAJ_B=<filtered.jsonl> MIX_B=0.5; SKIP_STEP0=1 skips the
# step-0 eval (already done elsewhere); EVAL_MODES sets the modes of the last-step eval (default real,select).
# Submit from the repo root (add --nodelist to pin a node).
#SBATCH --job-name=distill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --output=logs/distill_%j.out
#SBATCH --error=logs/distill_%j.err

set -uo pipefail
MAIN_REPO="/path/to/repo"
MODEL="$MAIN_REPO/models/Ouro-1.4B-Thinking"
RUN="${RUN_ROOT:-/path/to/runs/distill/runs}/$NAME"
SPLIT_FILE="adaptive_depth/distill/splits/dapo480_split.json"
EVAL_SPLIT="${EVAL_SPLIT:-overfit32}"
EVAL_QS="${EVAL_QS:-0.01,0.05,0.2,0.5}"
N_EVAL="${N_EVAL:-4}"
MAX_STEPS="${MAX_STEPS:-400}"
SAVE_EVERY="${SAVE_EVERY:-40}"
source "$MAIN_REPO/.venv/bin/activate"
mkdir -p logs "$RUN/eval"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export VLLM_DISABLE_COMPILE_CACHE=1
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache}"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"
echo "distill $NAME on $(hostname), run dir $RUN"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EVAL_WATCH="${EVAL_WATCH:-0}"
if [[ "$EVAL_WATCH" == 1 ]]; then TRAIN_GPUS=0,1,2,3; NTRAIN=4; EVAL_GPUS=(4 5 6 7)
else TRAIN_GPUS=0,1,2,3,4,5,6,7; NTRAIN=8; EVAL_GPUS=(0 1 2 3 4 5 6 7); fi

CUDA_VISIBLE_DEVICES=$TRAIN_GPUS torchrun --nproc_per_node $NTRAIN --master_port 29517 adaptive_depth/distill/train_distill.py \
    --traj "$TRAJ" --out_dir "$RUN" --max_steps "$MAX_STEPS" --batch_size "${BATCH:-64}" --lr "${LR:-1e-6}" \
    --save_every "$SAVE_EVERY" --run_name "$NAME" ${INIT:+--model_path "$INIT"} \
    ${TRAJ_B:+--traj_b "$TRAJ_B" --mix_b "${MIX_B:-0.5}"} > "$RUN/train.log" 2>&1 &
TRAIN=$!

evaluate() {  # $1 step, $2 model dir, $3 modes, $4 qs
    local out="$RUN/eval/step_$1" n=${#EVAL_GPUS[@]} pids=()
    [[ -f "$out/summary.json" ]] && return 0
    mkdir -p "$out"
    for g in $(seq 0 $((n - 1))); do
        CUDA_VISIBLE_DEVICES=${EVAL_GPUS[$g]} python adaptive_depth/eval/exit_gate_sweep.py --model_path "$2" \
            --qs "$4" --modes "$3" --n_samples "$N_EVAL" --split "$SPLIT_FILE:$EVAL_SPLIT" --out_dir "$out" \
            --shard $g --num_shards $n --chunk_size 8 > "$out/sweep_$g.log" 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
    python adaptive_depth/distill/eval_summary.py --eval_dir "$out" --step "$1" --groups "$EVAL_SPLIT" \
        --wandb_run "$NAME-eval" > "$out/summary.log" 2>&1
    echo "$(date) eval step $1 done"; grep -E "/acc|/depth" "$out/summary.log" | head -20
}

if [[ "$EVAL_WATCH" != 1 ]]; then
    wait $TRAIN; rc=$?; echo "$(date) training exit code $rc"
    [[ $rc == 0 && -f "$RUN/step_$MAX_STEPS/DONE" ]] || exit 1
    [[ "${SKIP_STEP0:-0}" == 1 ]] || evaluate 0 "$MODEL" real,select "$EVAL_QS,1.0"
    evaluate "$MAX_STEPS" "$RUN/step_$MAX_STEPS" "${EVAL_MODES:-real,select}" "$EVAL_QS,1.0"
    exit 0
fi

evaluate 0 "$MODEL" real,select "$EVAL_QS,1.0"
s=$SAVE_EVERY
while (( s <= MAX_STEPS )); do
    until [[ -f "$RUN/step_$s/DONE" ]]; do
        kill -0 $TRAIN 2>/dev/null || { [[ -f "$RUN/step_$s/DONE" ]] || { echo "training exited before step $s"; break 2; }; }
        sleep 60
    done
    if (( s + SAVE_EVERY > MAX_STEPS )); then evaluate $s "$RUN/step_$s" real,select "$EVAL_QS,1.0"
    else evaluate $s "$RUN/step_$s" real "$EVAL_QS"; fi
    s=$((s + SAVE_EVERY))
done
wait $TRAIN; echo "training exit code $?"
