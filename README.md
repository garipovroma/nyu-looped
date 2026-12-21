# Learning to Allocate Recurrent Depth for Reasoning

Code for the NYU Deep Learning (PhD track) final project: post-training the looped language model
[Ouro-1.4B-Thinking](https://arxiv.org/abs/2510.25741) to choose how many recurrent loops to use.

This repository contains only the code needed to run the experiments in the report. Model weights,
datasets and generated answers are not included.

## Main result

![Accuracy vs compute for the λ=2 depth policy](assets/depth_policy_lambda2.png)

Accuracy vs forward passes per answer on 512 held-out DAPO problems. Grey: fixed depth k=1..4. Blue: the λ=2 per-problem depth policy at successive training checkpoints (light to dark), each swept over test-time compute prices. Dashed green: per-problem upper bound. At the compute of k=2, the trained policy is about +12.8 points above the fixed-depth line.

## Contents

```
adaptive_depth/
  common/      depth policy, compute-penalized reward, vLLM patches for per-request / per-token depth and exit
  train/       RL training launcher for the depth policy
  eval/        fixed-depth sweeps, replay scoring and test-time re-pricing, exit-gate sweeps, checks
  analysis/    shuffle test, depth decisions by difficulty, exit-gate plots
  distill/     Ouro-style exit -> fair exit distillation (teacher generation, training, HF port of the exit)
grpo_experiments/   GRPO trainer (verl) used by the RL runs
math_utils/         prompting and answer checking
scripts/            one launcher per experiment (see below)
assets/             README figure
```

## Setup

- Python 3.12. Key versions: `torch==2.9.0`, `vllm==0.12.0`, `verl==0.6.1`, `transformers==4.57.3`,
  `math-verify==0.8.0`. Full list: `requirements.txt`.
- Weights: Ouro-1.4B-Thinking from Hugging Face.
- Data: DAPO-Math-17k. `adaptive_depth/eval/prepare_data.py` builds the JSONL files, including the 512-problem
  held-out set (DAPO-512). The distillation splits (DAPO-480: 400 train / 80 held-out, plus the extra
  training problems) are in `adaptive_depth/distill/splits/`.
- The scripts were run on a Slurm cluster. Paths are placeholders (`/path/to/repo`, `/path/to/models`,
  `/path/to/data`, `/path/to/runs`, `/path/to/hf_cache`); set them, or the matching environment variables
  (`MODEL_PATH`, `TRAIN_FILE`, `OUT_ROOT`, ...), before running. Account and partition lines were removed from the
  `#SBATCH` headers. Submit jobs from the repo root.

All generation uses temperature 1.0, top-p 0.7 and a 16,384-token limit. Compute is measured as forward passes
per answer = generated tokens × loops.

## Running the experiments

`scripts/` has one launcher per experiment. Set the paths in `scripts/env.sh`, then run the scripts from the repo
root, in order; each one submits Slurm jobs.

| Script | Experiment |
|---|---|
| `01_fixed_depth.sh` | Base model at fixed depth k=1..4 on DAPO-512, 16 answers per problem and depth |
| `02_depth_policy_rl.sh` | RL training of the per-problem depth policy, λ=2 |
| `03_policy_curves.sh` | Accuracy-vs-compute curves for every checkpoint, fixed-depth line and upper bound (the figure above) |
| `04_shuffle_test.sh` | Shuffle test and depth choices by problem difficulty |
| `05_token_depth_schedules.sh` | Per-token depth schedules (3→2, 2→3, uniform), fair and Ouro-style exit |
| `06_exit_gate_sweep.sh` | Ouro's exit gate over 16 thresholds q, fair vs Ouro-style exit, 80 held-out problems |
| `07_scatter_check.sh` | 1.4% of tokens at another depth, fair vs Ouro-style exit |
| `08_distill.sh gen`, then `08_distill.sh train` | Distilling Ouro-style exit into fair exit |

The sections below describe each experiment and the underlying commands.

## Experiments in the report

### Fixed depth

```bash
# k = 1..4 on DAPO-512, 4 answers per problem (array size = number of shards)
sbatch --array=0-4 --export=ALL,DATASET=dapo17k_eval512,SHARDS="1:1 2:1 3:1 4:2",N_SAMPLES=4 \
    adaptive_depth/eval/run_depth_sweep.slurm
```

Run it again with `SEED=1,N_SAMPLES=12` for the 16-answer table used by the upper bound and the shuffle test.
The leave-one-out per-problem upper bound is `upper_bound_curve` in `adaptive_depth/eval/policy_lambda_sweep.py`.

### Per-problem depth policy with RL

The policy is a copy of Ouro reading the prompt with one loop, plus a linear layer (2048 → 4) on the last prompt
token. It picks one depth k ∈ {1,2,3,4} for the whole answer. The generator is frozen. The reward is
`correct − λ · n_tokens · k / (16384 · 4)`, optimised with Dr. GRPO (group-mean baseline, no std normalisation)
and an entropy bonus.

```bash
sbatch --gres=gpu:8 --export=ALL,FREEZE_LM=1,DEPTH_POLICY=1-2-3-4,DEPTH_POLICY_MODEL=/path/to/models/Ouro-1.4B-Thinking,\
DEPTH_POLICY_MODEL_LOOPS=1,DEPTH_POLICY_LR=3e-7,DEPTH_POLICY_ENTROPY=0.05,LAMBDA=2.0,PENALTY_MODE=flops,NO_STD_NORM=1,\
TOP_P=0.7,SHUFFLE_ROLLOUTS=1,NUM_GENERATIONS=16,NUM_PROMPTS_PER_BATCH=64,NUM_EPOCHS=1,SAVE_STEPS=10,EVAL_AFTER=0,\
TRAIN_FILE=/path/to/data/dapo17k_train.jsonl adaptive_depth/train/run_grpo_fixed_depth.slurm
```

Test-time re-pricing turns each checkpoint into a full accuracy-vs-compute curve: each problem gets
`argmax_k log π(k|x) − β·f_k` for a sweep of β. It is scored by replay on the saved fixed-depth answers, so no new
generation is needed.

```bash
python adaptive_depth/eval/policy_lambda_sweep.py --help
```

### Shuffle test

```bash
python adaptive_depth/analysis/shuffle_test.py --help      # permute π(k|x) within difficulty groups / globally
python adaptive_depth/analysis/depth_decisions.py --help   # depth shares by difficulty
```

### Exit implementations

`adaptive_depth/common/ouro_exit_gate.py` patches vLLM so that each request can use Ouro's exit gate (threshold q)
in one of two modes:

- `select` ("Ouro-style"): all loops are computed and the output comes from the exit loop, as in Ouro's
  reference code;
- `real` ("fair"): the token stops, and its exit-loop K/V is copied into the deeper loops' caches.

`adaptive_depth/eval/verify_exit_force.py` checks in fp32 that forcing every token to exit at d reproduces plain
depth-d decoding. Prefix caching must stay off.

### Per-token depth schedules

```bash
# sbatch --export splits on commas, so list-valued variables are exported in the shell
export SCHEDULES=3to2,2to3,uniform QS=
sbatch --array=0-7 --export=ALL,KEEP_DUPS=1,NUM_SHARDS=8,N_SAMPLES=4,TAG=dapo512-sched \
    adaptive_depth/eval/run_exit_gate_sweep.slurm
```

### Ouro's exit gate, fair vs Ouro-style

```bash
export QS=0.001,0.003,0.005,0.01,0.02,0.05,0.075,0.09,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5
sbatch --array=0-7 --export=ALL,SPLIT=adaptive_depth/distill/splits/dapo480_split.json:heldout,NUM_SHARDS=8,\
N_SAMPLES=4,TAG=heldout80-gate adaptive_depth/eval/run_exit_gate_sweep.slurm
```

### Why fair exit breaks: 1.4% of tokens at another depth (Table 1)

Every answer token runs 3 loops except a random 1.4% that run d ∈ {1, 2, 4}, under fair or Ouro-style exit. There
are 6 array tasks; the all-k=3 baseline is `forced_depth_acc.py plain --k 3`.

```bash
OUT=/path/to/runs/scatter_check sbatch --array=0-5 --gres=gpu:1 adaptive_depth/common/run_scatter_check.slurm
```

### Distilling Ouro-style exit into fair exit

The student is Ouro under fair exit, with all weights trained except the exit gate. The teacher is the frozen
original under Ouro-style exit at the same q. The loss is full-vocabulary reverse KL on 32 teacher trajectories
per problem.

```bash
# 1. teacher trajectories (q per trajectory drawn from 0.01-0.6)
sbatch --array=0-7 --export=ALL,SPLIT_KEY=train,N_SAMPLES=32,NUM_SHARDS=8,TAG=train400-n32 \
    adaptive_depth/distill/run_gen_teacher.slurm
# 2. training + evaluation on the 80 held-out problems
NAME=scale2000-n32 TRAJ='/path/to/runs/distill/gen/<tag>/traj*.jsonl' sbatch --export=ALL adaptive_depth/distill/run_distill.slurm
```

`adaptive_depth/distill/check_hf_port.py` checks the HF port of the exit (`ouro_exit_hf.py`) against vLLM.

## Notes

- `adaptive_depth/common/test_*.py` are unit tests for the policy, reward and depth patch.
- `forced_depth_acc.py policy` and the non-verl path of `grpo_train.py` need modules that are not part of this
  repository. Neither is used by the experiments above.

## Credits

The GRPO training code in `grpo_experiments/` and `math_utils/` comes from the RLTT codebase for looped Ouro models
(Jonathan C. Williams and collaborators), on which this project was built. It has been extended here with the depth
policy, the compute penalty and per-sample depth. Ouro models: Zhu et al., *Scaling Latent Reasoning via Looped
Language Models*, 2025.
