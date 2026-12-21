#!/usr/bin/env python3
"""Fixed-depth sweep for Ouro on a math dataset (Phase 0 in adaptive_depth/HISTORY.md).

Runs the model at one loop count k and writes one JSONL row per sample:

    {pid, dataset, level, subject, model, run, k, sample_idx, correct, n_tokens,
     prompt_tokens, forward_passes, truncated, has_boxed, extracted_pred, gold, response}

forward_passes = n_tokens * k (passes of the shared layer stack over generated tokens;
prompt prefill is recorded separately as prompt_tokens). Run once per k, e.g. via
run_depth_sweep.slurm, then aggregate with analyze.py.

Problems can be split across jobs with --shard/--num_shards (each shard writes its own
samples file), and are generated in chunks that are appended as they finish, so a job that
hits its time limit resumes where it stopped when resubmitted.

Usage:
    python adaptive_depth/eval/depth_sweep.py --k 4 --out_dir runs/.../k4
    python adaptive_depth/eval/depth_sweep.py --k 8 --shard 0 --num_shards 4 --out_dir runs/.../k8
    python adaptive_depth/eval/depth_sweep.py --k 1 --limit 50 --out_dir /tmp/pilot/k1
"""

import argparse
import json
import logging
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from common import REPO_ROOT, DATASETS, build_prompt, grade, load_problems, make_depth_model_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("depth_sweep")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, required=True, help="Number of recurrent steps (total_ut_steps)")
    p.add_argument("--model_path", default=os.path.join(REPO_ROOT, "models", "Ouro-1.4B-Thinking"))
    p.add_argument("--model_name", default=None, help="Label stored in each row (default: basename of model_path)")
    p.add_argument("--run", default="base", help="Run label stored in each row (e.g. base, grpo-lambda0.1)")
    p.add_argument("--dataset", default="math500", choices=sorted(DATASETS))
    p.add_argument("--data_file", default=None, help="Override the dataset's JSONL path")
    p.add_argument("--limit", type=int, default=None, help="Fixed random subset of problems (pilot)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--chunk_size", type=int, default=100, help="Problems per generate() call; results are saved after each")
    p.add_argument("--n_samples", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.7)
    p.add_argument("--max_new_tokens", type=int, default=16384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--overwrite", action="store_true")
    # Learned depth policy (adaptive_depth/common/depth_policy.py): each problem runs at the head's
    # greedy depth instead of a fixed k; the engine is built with --k loops (the largest depth) and the
    # per-request depth patch picks each sample's output loop. Rows record the chosen depth as k.
    p.add_argument("--depth_policy", default=None, help="Depth-head checkpoint (step_N.pt or latest.pt)")
    p.add_argument("--depth_policy_features", default=None, help="Comma-separated extract_features.py outputs")
    p.add_argument("--depth_policy_problems", default=None, help="Comma-separated JSONL files of those features")
    # Precomputed depths (e.g. a fine-tuned policy model's greedy choices, replay_depth_policy.py --depth_map_out):
    # JSON {unique_id: k}; like --depth_policy, the engine is built with --k loops and each request runs at its k.
    p.add_argument("--depth_map", default=None, help="JSON {unique_id: depth} for per-problem depths, or "
                   "{unique_id: [depth per sample]} (n_samples entries) to run each sample at its own depth")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = "" if args.num_shards == 1 else f".shard{args.shard}of{args.num_shards}"
    samples_path = os.path.join(args.out_dir, f"samples{suffix}.jsonl")
    meta_path = os.path.join(args.out_dir, f"meta{suffix}.json")
    if os.path.exists(meta_path) and not args.overwrite:
        logger.info(f"{meta_path} exists; skipping (pass --overwrite to redo)")
        return
    if args.overwrite and os.path.exists(samples_path):
        os.remove(samples_path)

    depth_of = None
    depth_map = None
    if args.depth_map:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import sys
        sys.path.insert(0, REPO_ROOT)
        from adaptive_depth.common import ouro_depth
        ouro_depth.patch_vllm()
        with open(args.depth_map) as f:
            depth_map = {str(k): ([int(x) for x in v] if isinstance(v, list) else int(v))
                         for k, v in json.load(f).items()}
        flat = [x for v in depth_map.values() for x in (v if isinstance(v, list) else [v])]
        if max(flat) > args.k:
            raise ValueError(f"--k {args.k} is below the largest mapped depth {max(flat)}")
        if any(isinstance(v, list) and len(v) != args.n_samples for v in depth_map.values()):
            raise ValueError(f"per-sample depth lists must have --n_samples={args.n_samples} entries")
    if args.depth_policy:
        # The depth patch needs the engine in this process.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import sys
        import torch
        sys.path.insert(0, REPO_ROOT)
        from adaptive_depth.common import ouro_depth
        from adaptive_depth.common.depth_policy import DepthPolicy
        ouro_depth.patch_vllm()
        state = torch.load(args.depth_policy, weights_only=False)
        state = state.get("policy", state)
        policy = DepthPolicy(args.depth_policy_features.split(","), args.depth_policy_problems.split(","),
                             depths=state["depths"], raw_features=state.get("raw_features", False))
        policy.load_state_dict(state)
        if max(policy.depths) != args.k:
            raise ValueError(f"--k {args.k} must equal the policy's largest depth {max(policy.depths)}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm

    model_name = args.model_name or os.path.basename(os.path.normpath(args.model_path))
    all_rows = load_problems(args.data_file or args.dataset, args.limit)
    seed_of = {r["unique_id"]: args.seed * 1_000_003 + i for i, r in enumerate(all_rows)}
    rows = all_rows[args.shard::args.num_shards]
    logger.info(f"Loaded {len(rows)} {args.dataset} problems (shard {args.shard}/{args.num_shards})")
    done = set()
    if os.path.exists(samples_path):
        # Keep only problems with all samples written (a killed job can leave a partial line).
        per_pid = {}
        with open(samples_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                per_pid.setdefault(rec["pid"], []).append(line)
        done = {pid for pid, lines in per_pid.items() if len(lines) == args.n_samples}
        with open(samples_path, "w") as f:
            for pid in done:
                f.writelines(per_pid[pid])
        logger.info(f"Resuming: {len(done)} problems already done")
    todo = [r for r in rows if r["unique_id"] not in done]
    if args.depth_policy:
        chosen = policy.greedy_depths([r["problem"] for r in todo]).tolist() if todo else []
        depth_of = {r["unique_id"]: int(d) for r, d in zip(todo, chosen)}
    if depth_map is not None:
        missing = [r["unique_id"] for r in todo if r["unique_id"] not in depth_map]
        if missing:
            raise KeyError(f"{len(missing)} problems missing from --depth_map, e.g. {missing[0]}")
        depth_of = {r["unique_id"]: depth_map[r["unique_id"]] for r in todo}

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    prompts = [build_prompt(r["problem"], tokenizer) for r in todo] or [""]
    max_prompt = max(len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts)

    depth_model = make_depth_model_dir(args.model_path, args.k, args.out_dir)
    llm = LLM(
        model=depth_model,
        tokenizer=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_prompt + args.max_new_tokens + 16,
        seed=args.seed,
    )
    engine_k = getattr(llm.llm_engine.model_config.hf_config, "total_ut_steps", None)
    if engine_k != args.k:
        raise RuntimeError(f"vLLM engine has total_ut_steps={engine_k}, expected {args.k}")
    logger.info(f"vLLM engine ready with total_ut_steps={engine_k}")

    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None

    def sampling_for(row):
        # Per-problem seed: results don't depend on sharding, chunking or resumes.
        sp = SamplingParams(n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_new_tokens, seed=seed_of[row["unique_id"]],
                            stop_token_ids=stop_ids)
        if depth_of is not None:
            sp.extra_args = {"ut_depth": depth_of[row["unique_id"]]}
        return sp

    per_sample = depth_of is not None and any(isinstance(v, list) for v in depth_of.values())

    def depth_for(row, j):
        if depth_of is None:
            return args.k
        d = depth_of[row["unique_id"]]
        return d[j] if isinstance(d, list) else d

    t0 = time.time()
    for start in range(0, len(todo), args.chunk_size):
        chunk = todo[start:start + args.chunk_size]
        if per_sample:
            # Each sample at its own depth: one n=1 request per sample, with its own seed.
            reqs, sps, owners = [], [], []
            for i, row in enumerate(chunk):
                for j in range(args.n_samples):
                    sp = SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p,
                                        max_tokens=args.max_new_tokens, seed=seed_of[row["unique_id"]] * 97 + j,
                                        stop_token_ids=stop_ids)
                    sp.extra_args = {"ut_depth": depth_for(row, j)}
                    reqs.append(prompts[start + i]); sps.append(sp); owners.append((row, j))
            outs = llm.generate(reqs, sps)
            items = [(row, j, out, out.outputs[0]) for (row, j), out in zip(owners, outs)]
        else:
            outputs = llm.generate(prompts[start:start + args.chunk_size], [sampling_for(r) for r in chunk])
            items = [(row, j, out, comp) for row, out in zip(chunk, outputs) for j, comp in enumerate(out.outputs)]
        with open(samples_path, "a") as f:
            for row, j, out, comp in items:
                if True:
                    g = grade(comp.text, row["answer"])
                    n_tokens = len(comp.token_ids)
                    rec = {
                        "pid": row["unique_id"],
                        "dataset": args.dataset,
                        "level": row.get("level"),
                        "subject": row.get("subject"),
                        "model": model_name,
                        "run": args.run,
                        "k": depth_for(row, j),
                        "sample_idx": j,
                        "correct": g["correct"],
                        "n_tokens": n_tokens,
                        "prompt_tokens": len(out.prompt_token_ids),
                        "forward_passes": n_tokens * depth_for(row, j),
                        "truncated": comp.finish_reason == "length",
                        "has_boxed": g["has_boxed"],
                        "extracted_pred": g["extracted_pred"],
                        "gold": row["answer"],
                        "response": comp.text,
                    }
                    f.write(json.dumps(rec) + "\n")
        logger.info(f"Saved {start + len(chunk)}/{len(todo)} problems ({(time.time() - t0) / 60:.1f} min)")
    gen_time = time.time() - t0

    with open(samples_path) as f:
        recs = [json.loads(line) for line in f]
    n_total = len(recs)
    n_correct = sum(r["correct"] for r in recs)
    n_trunc = sum(r["truncated"] for r in recs)
    n_tokens_total = sum(r["n_tokens"] for r in recs)

    summary = {
        "k": args.k,
        "accuracy": n_correct / n_total,
        "truncation_rate": n_trunc / n_total,
        "mean_tokens": n_tokens_total / n_total,
        "n_problems": len(rows),
        "n_samples_total": n_total,
    }
    meta = {
        "summary": summary,
        "args": vars(args),
        "model_name": model_name,
        "max_prompt_tokens": max_prompt,
        "generation_time_this_job_sec": gen_time,
        "vllm_version": vllm.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Summary: " + json.dumps(summary))


if __name__ == "__main__":
    main()
