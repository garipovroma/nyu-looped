#!/usr/bin/env python3
"""Ouro with its learned early-exit gate: sweep the CDF threshold q on a math dataset.

One vLLM engine with all K loops; each token exits at the first loop whose exit CDF reaches q (see
adaptive_depth/common/ouro_exit_gate.py). Modes: "real" (no computation after a token's exit loop) and "select"
(Ouro's released code: all loops computed, output from the exit loop); both share sampling seeds. Every (problem, q, sample) is its own n=1 request, seeded by
(problem, sample) only, so all q values share sampling seeds. One JSONL row per sample:

    {pid, mode, q, sample_idx, correct, n_tokens, forward_passes, mean_depth, depth_counts, n_counted,
     truncated, has_boxed, extracted_pred, gold, response, prompt_tokens}

forward_passes = sum over generated tokens of the exit depth (the fixed-depth sweep's n_tokens * k);
n_counted should equal n_tokens (number of counted forwards).

    python adaptive_depth/eval/exit_gate_sweep.py --dataset dapo17k_eval512 --qs 0.2,0.5,0.8 \
        --n_samples 4 --out_dir runs/.../exitgate --shard 0 --num_shards 8
"""

import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the patch needs the engine in this process

from common import REPO_ROOT, DATASETS, build_prompt, grade, load_problems, make_depth_model_dir

sys.path.insert(0, REPO_ROOT)
from adaptive_depth.common import ouro_exit_gate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("exit_gate_sweep")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qs", default="", help="Comma-separated exit thresholds q")
    p.add_argument("--switches", default="", help="Fixed-depth switch schedules, e.g. 3:2,2:3 = depth 3 for the first "
                   "S generated tokens (and the prompt), then depth 2; real exit (no compute above the depth)")
    p.add_argument("--switch_at", default=None, help="JSON {pid: S}: switch position per problem")
    p.add_argument("--schedules", default="", help="Per-token depth schedules (ouro_exit_gate.schedule_depth), e.g. "
                   "2to3,3to2,uniform; prompt tokens use all loops; run under every --modes value")
    p.add_argument("--modes", default="real,select", help="exit_mode values: real (frozen after exit), select (Ouro HF)")
    p.add_argument("--k", type=int, default=4, help="Loops in the engine (max depth)")
    p.add_argument("--model_path", default=os.path.join(REPO_ROOT, "models", "Ouro-1.4B-Thinking"))
    p.add_argument("--dataset", default="dapo17k_eval512", choices=sorted(DATASETS))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--chunk_size", type=int, default=16, help="Problems per generate() call (x len(qs) x n_samples requests)")
    p.add_argument("--n_samples", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.7)
    p.add_argument("--max_new_tokens", type=int, default=16384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--enforce_eager", action="store_true")
    p.add_argument("--keep_train_dups", action="store_true", help="keep all 512 (default: DAPO-480)")
    p.add_argument("--split", default=None, help="FILE.json:KEY - only the problem ids in that list (e.g. the "
                   "distill split adaptive_depth/distill/splits/dapo480_split.json:overfit32)")
    return p.parse_args()


def main():
    args = parse_args()
    qs = [float(x) for x in args.qs.split(",") if x]
    modes = args.modes.split(",")
    combos = [(m, q) for m in modes for q in qs]
    # switch schedules: mode "switch{a}to{b}", q = 1.0 (unused: the depth is forced)
    switches = {f"switch{a}to{b}": (int(a), int(b)) for a, b in (x.split(":") for x in args.switches.split(",") if x)}
    combos += [(m, 1.0) for m in switches]
    switch_at = json.load(open(args.switch_at)) if switches else {}
    # per-token schedules under each exit mode: mode "sched_{name}_{real|select}"
    schedules = {f"sched_{x}_{em}": (x, em) for x in args.schedules.split(",") if x for em in modes}
    combos += [(m, 1.0) for m in schedules]
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = "" if args.num_shards == 1 else f".shard{args.shard}of{args.num_shards}"
    samples_path = os.path.join(args.out_dir, f"samples{suffix}.jsonl")
    meta_path = os.path.join(args.out_dir, f"meta{suffix}.json")

    ouro_exit_gate.patch_vllm()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    all_rows = load_problems(args.dataset, args.limit)
    seed_of = {r["unique_id"]: args.seed * 1_000_003 + i for i, r in enumerate(all_rows)}
    if args.dataset == "dapo17k_eval512" and not args.keep_train_dups:
        # DAPO-480: drop the 32 problems whose text is also in RL's training set (replay_depth_policy.set_dedup_eval).
        norm = lambda t: " ".join(t.split())  # noqa: E731
        seen = {norm(json.loads(l)["problem"]) for l in open(DATASETS["dapo17k_train"])}
        all_rows = [r for r in all_rows if norm(r["problem"]) not in seen]
        logger.info(f"DAPO-480: {len(all_rows)} problems after dropping training-set twins")
    if args.split:
        f, key = args.split.rsplit(":", 1)
        keep = set(json.load(open(f))[key])
        all_rows = [r for r in all_rows if r["unique_id"] in keep]
        logger.info(f"--split {args.split}: {len(all_rows)} problems")
    rows = all_rows[args.shard::args.num_shards]
    # Resume: a (pid, q) is done when all its samples are written.
    done = {}
    if os.path.exists(samples_path):
        keep = []
        for line in open(samples_path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            keep.append(line)
            done.setdefault((r["pid"], r.get("mode", "real"), r["q"]), []).append(line)
        complete = {key for key, v in done.items() if len(v) == args.n_samples}
        with open(samples_path, "w") as f:
            for key in complete:
                f.writelines(done[key])
        done = complete
    todo = [r for r in rows if any((r["unique_id"], m, q) not in done for m, q in combos)]
    logger.info(f"{len(rows)} problems in shard, {len(todo)} to do, qs={qs}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    prompts = {r["unique_id"]: build_prompt(r["problem"], tokenizer) for r in todo}
    max_prompt = max([len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts.values()] or [64])
    llm = LLM(model=make_depth_model_dir(args.model_path, args.k, args.out_dir), tokenizer=args.model_path,
              trust_remote_code=True, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=max_prompt + args.max_new_tokens + 16, seed=args.seed, enforce_eager=args.enforce_eager,
              # Off: a prompt's KV depends on q/mode under real exit, so cached prompt blocks must not be shared.
              enable_prefix_caching=False)
    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None

    t0 = time.time()
    n_mismatch = 0
    for start in range(0, len(todo), args.chunk_size):
        chunk = todo[start:start + args.chunk_size]
        reqs, sps, owners = [], [], []
        for row in chunk:
            for m, q in combos:
                if (row["unique_id"], m, q) in done:
                    continue
                for j in range(args.n_samples):
                    sp = SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p,
                                        max_tokens=args.max_new_tokens, seed=seed_of[row["unique_id"]] * 97 + j,
                                        stop_token_ids=stop_ids)
                    sp.extra_args = {"exit_q": q, "exit_mode": m, "exit_slot": len(owners) + 1}  # slot 0 = unlabeled
                    if m in switches:
                        a, b = switches[m]
                        sp.extra_args.update(exit_mode="real", exit_force=a,
                                             exit_force_switch=[int(switch_at[row["unique_id"]]), b])
                    if m in schedules:
                        name, em = schedules[m]
                        sp.extra_args.update(exit_mode=em, exit_schedule=name)
                    reqs.append(prompts[row["unique_id"]]); sps.append(sp); owners.append((row, m, q, j))
        ouro_exit_gate.reset_counts()
        outs = llm.generate(reqs, sps)
        counts = ouro_exit_gate.read_counts(range(1, len(owners) + 1))
        with open(samples_path, "a") as f:
            for slot, ((row, m, q, j), out) in enumerate(zip(owners, outs), start=1):
                comp = out.outputs[0]
                g = grade(comp.text, row["answer"])
                c = [int(round(x)) for x in counts[slot]]
                n_tokens = len(comp.token_ids)
                n_mismatch += sum(c) != n_tokens
                fwd = sum((d + 1) * x for d, x in enumerate(c))
                f.write(json.dumps({
                    "pid": row["unique_id"], "dataset": args.dataset, "mode": m, "q": q, "sample_idx": j,
                    "correct": g["correct"], "n_tokens": n_tokens, "prompt_tokens": len(out.prompt_token_ids),
                    "forward_passes": fwd, "mean_depth": fwd / max(sum(c), 1), "depth_counts": c,
                    "n_counted": sum(c), "truncated": comp.finish_reason == "length", "has_boxed": g["has_boxed"],
                    "extracted_pred": g["extracted_pred"], "gold": row["answer"], "response": comp.text,
                    **({"switch_at": int(switch_at[row["unique_id"]])} if m in switches else {}),
                }) + "\n")
        logger.info(f"Saved {start + len(chunk)}/{len(todo)} problems ({(time.time() - t0) / 60:.1f} min), "
                    f"count mismatches so far {n_mismatch}")

    recs = [json.loads(l) for l in open(samples_path)]
    summary = {}
    for m, q in combos:
        rq = [r for r in recs if r["q"] == q and r.get("mode", "real") == m]
        if rq:
            summary[f"{m}/q={q}"] = {"acc": sum(r["correct"] for r in rq) / len(rq),
                               "fwd": sum(r["forward_passes"] for r in rq) / len(rq),
                               "mean_depth": sum(r["forward_passes"] for r in rq) / max(sum(r["n_counted"] for r in rq), 1),
                               "tokens": sum(r["n_tokens"] for r in rq) / len(rq), "n": len(rq)}
    json.dump({"summary": summary, "args": vars(args), "count_mismatches": n_mismatch,
               "generation_time_this_job_sec": time.time() - t0, "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
              open(meta_path, "w"), indent=2)
    logger.info("Summary: " + json.dumps(summary))


if __name__ == "__main__":
    main()
