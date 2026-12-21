#!/usr/bin/env python3
"""Pre-generate teacher (ouro_impl = exit_mode "select") trajectories for ouro -> fair distillation.

For every problem in --split_key of the split file and sample j < n_samples, draw q uniformly from --q_choices
(seeded by (problem, j), so reruns and shards agree), generate one answer with Ouro's exit gate at that q in
vLLM (adaptive_depth/common/ouro_exit_gate.py), and save the exact token ids and the sampled tokens' log-probs
(raw model distribution; temperature 1) so training can teacher-force the same sequence. One JSONL row per
trajectory:

    {pid, sample_idx, q, mode, prompt_ids, response_ids, response_logprobs, n_tokens, truncated, correct,
     forward_passes, mean_depth, depth_counts, response, gold}

Sharded over problems, resumable (a problem is done when all its samples are written).

    python adaptive_depth/distill/gen_teacher.py --split_key overfit32 --n_samples 32 --out_dir <dir> \
        --shard 0 --num_shards 8
"""

import argparse
import json
import logging
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the patch needs the engine in this process

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
from common import REPO_ROOT, build_prompt, grade, load_problems, make_depth_model_dir  # noqa: E402

sys.path.insert(0, REPO_ROOT)
from adaptive_depth.common import ouro_exit_gate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("gen_teacher")

Q_CHOICES = "0.01,0.02,0.05,0.1,0.2,0.25,0.3,0.4,0.5,0.6"


def draw_q(pid, j, choices, seed):
    return random.Random(f"{seed}/{pid}/{j}").choice(choices)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split_file", default=os.path.join(HERE, "splits", "dapo480_split.json"))
    p.add_argument("--split_key", default="overfit32")
    p.add_argument("--dataset", default="dapo17k_eval512", help="dataset the split's pids come from")
    p.add_argument("--q_choices", default=Q_CHOICES)
    p.add_argument("--mode", default="select", help="select = ouro_impl (teacher)")
    p.add_argument("--n_samples", type=int, default=32)
    p.add_argument("--model_path", default="/path/to/models/Ouro-1.4B-Thinking")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--chunk_size", type=int, default=4, help="Problems per generate() call")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.7)
    p.add_argument("--max_new_tokens", type=int, default=16384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    return p.parse_args()


def main():
    args = parse_args()
    choices = [float(x) for x in args.q_choices.split(",")]
    pids = json.load(open(args.split_file))[args.split_key]
    by_pid = {r["unique_id"]: r for r in load_problems(args.dataset)}
    rows = [by_pid[p] for p in pids][args.shard::args.num_shards]
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = "" if args.num_shards == 1 else f".shard{args.shard}of{args.num_shards}"
    path = os.path.join(args.out_dir, f"traj{suffix}.jsonl")
    meta_path = os.path.join(args.out_dir, f"meta{suffix}.json")

    # Resume: keep only problems with all samples written.
    done = set()
    if os.path.exists(path):
        got = {}
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            got.setdefault(r["pid"], []).append(line)
        with open(path, "w") as f:
            for pid, lines in got.items():
                if len(lines) == args.n_samples:
                    f.writelines(lines)
                    done.add(pid)
    todo = [r for r in rows if r["unique_id"] not in done]
    logger.info(f"{len(rows)} problems in shard, {len(todo)} to do")

    ouro_exit_gate.patch_vllm()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    prompts = {r["unique_id"]: build_prompt(r["problem"], tokenizer) for r in todo}
    max_prompt = max([len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts.values()] or [64])
    llm = LLM(model=make_depth_model_dir(args.model_path, 4, args.out_dir), tokenizer=args.model_path,
              trust_remote_code=True, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=max_prompt + args.max_new_tokens + 16, seed=args.seed,
              enable_prefix_caching=False)  # under real exit a prompt's KV depends on q/mode
    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None

    t0 = time.time()
    for start in range(0, len(todo), args.chunk_size):
        chunk = todo[start:start + args.chunk_size]
        reqs, sps, owners = [], [], []
        for i_row, row in enumerate(chunk):
            pid = row["unique_id"]
            for j in range(args.n_samples):
                q = draw_q(pid, j, choices, args.seed)
                sp = SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens,
                                    seed=random.Random(f"seed/{args.seed}/{pid}/{j}").randrange(2**31),
                                    stop_token_ids=stop_ids, logprobs=0)
                sp.extra_args = {"exit_q": q, "exit_mode": args.mode, "exit_slot": len(owners) + 1}
                reqs.append(prompts[pid]); sps.append(sp); owners.append((row, j, q))
        ouro_exit_gate.reset_counts()
        outs = llm.generate(reqs, sps)
        counts = ouro_exit_gate.read_counts(range(1, len(owners) + 1))
        with open(path, "a") as f:
            for slot, ((row, j, q), out) in enumerate(zip(owners, outs), start=1):
                comp = out.outputs[0]
                c = [int(round(x)) for x in counts[slot]]
                fwd = sum((d + 1) * x for d, x in enumerate(c))
                # logprobs=0: each position's dict holds the sampled token (raw model log-prob)
                lps = [lp[t].logprob for lp, t in zip(comp.logprobs or [], comp.token_ids)]
                f.write(json.dumps({
                    "pid": row["unique_id"], "sample_idx": j, "q": q, "mode": args.mode,
                    "prompt_ids": list(out.prompt_token_ids), "response_ids": list(comp.token_ids),
                    "response_logprobs": lps, "n_tokens": len(comp.token_ids),
                    "truncated": comp.finish_reason == "length", "correct": grade(comp.text, row["answer"])["correct"],
                    "forward_passes": fwd, "mean_depth": fwd / max(sum(c), 1), "depth_counts": c,
                    "response": comp.text, "gold": row["answer"],
                }) + "\n")
        logger.info(f"saved {start + len(chunk)}/{len(todo)} problems ({(time.time() - t0) / 60:.1f} min)")

    json.dump({"args": vars(args), "time_sec": time.time() - t0, "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
              open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
