#!/usr/bin/env python3
"""Recount exit depths of exit_gate_sweep.py answers whose depth counts were inflated by preemption recompute.

Before the dedupe fix in ouro_exit_gate.py, a request that vLLM preempted and recomputed had its re-run positions
counted again (n_counted > n_tokens). Text and correctness are fine; only depth_counts / forward_passes are wrong.
Here every affected answer is replayed as one prefill (prompt + answer tokens) through the patched engine with the
same q and mode: exit decisions are causal, so the prefill gives each answer token the exit loop it had while
decoding (up to bf16 batch noise). As a check, a random sample of unaffected answers is recounted too and compared
with their original counts.

Writes <gate_dir>/fixed/samples.shard*.jsonl (all rows; recounted ones get "recounted": true) and recount_check.json.
    python adaptive_depth/eval/exit_gate_recount.py <gate_dir> [--n_check 300]
"""
import argparse
import glob
import json
import os
import random
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from common import REPO_ROOT, build_prompt, load_problems, make_depth_model_dir

sys.path.insert(0, REPO_ROOT)
from adaptive_depth.common import ouro_exit_gate  # noqa: E402

MODEL = "/path/to/models/Ouro-1.4B-Thinking"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate_dir")
    ap.add_argument("--n_check", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.gate_dir}/samples.shard*.jsonl"))
    rows = {f: [json.loads(l) for l in open(f)] for f in files}
    bad = [(f, i) for f in files for i, r in enumerate(rows[f]) if r["n_counted"] != r["n_tokens"]]
    good = [(f, i) for f in files for i, r in enumerate(rows[f]) if r["n_counted"] == r["n_tokens"]]
    check = random.Random(0).sample(good, min(args.n_check, len(good)))
    print(f"{len(bad)} rows to recount, {len(check)} unaffected rows as a check")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    ouro_exit_gate.patch_vllm()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    problem = {r["unique_id"]: r["problem"] for r in load_problems("dapo17k_eval512")}
    llm = LLM(model=make_depth_model_dir(MODEL, 4, args.gate_dir), tokenizer=MODEL, trust_remote_code=True,
              dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=20000, seed=0, enable_prefix_caching=False)

    todo = bad + check
    result, skipped = {}, 0
    for start in range(0, len(todo), args.batch):
        part = todo[start:start + args.batch]
        reqs, sps, keys = [], [], []
        for f, i in part:
            r = rows[f][i]
            p_ids = tok(build_prompt(problem[r["pid"]], tok), add_special_tokens=False).input_ids
            a_ids = tok(r["response"], add_special_tokens=False).input_ids
            n = r["n_tokens"]
            ids = a_ids[:n]  # text may not round-trip exactly; counts get rescaled to n_tokens below
            if len(ids) < 0.9 * n:
                skipped += 1
                continue
            sp = SamplingParams(n=1, temperature=0.0, max_tokens=1)
            # forwards that produced the answer tokens: positions len(p_ids)-1 .. len(p_ids)+len(ids)-2
            sp.extra_args = {"exit_q": r["q"], "exit_mode": r.get("mode", "real"), "exit_slot": len(keys) + 1,
                             "exit_count_from": len(p_ids) - 1}
            reqs.append({"prompt_token_ids": p_ids + ids[:-1]}); sps.append(sp); keys.append((f, i))
        ouro_exit_gate.reset_counts()
        llm.generate(reqs, sps, use_tqdm=False)
        counts = ouro_exit_gate.read_counts(range(1, len(keys) + 1))
        for slot, key in enumerate(keys, start=1):
            c = [float(x) for x in counts[slot]]
            k = rows[key[0]][key[1]]["n_tokens"] / max(sum(c), 1)  # rescale if retokenized length differs
            result[key] = [round(x * k) for x in c] if abs(k - 1) < 1e-9 else [x * k for x in c]
        print(f"{min(start + args.batch, len(todo))}/{len(todo)} done, skipped {skipped}", flush=True)

    # check: recount vs original on unaffected rows
    same_n = exact = 0
    diffs = []
    for key in check:
        if key not in result:
            continue
        r = rows[key[0]][key[1]]
        c = result[key]
        same_n += sum(c) == r["n_tokens"]
        exact += c == r["depth_counts"]
        o = sum((d + 1) * x for d, x in enumerate(r["depth_counts"])) / max(r["n_tokens"], 1)
        n_ = sum((d + 1) * x for d, x in enumerate(c)) / max(sum(c), 1)
        diffs.append(n_ - o)
    chk = {"n_check": len(diffs), "count_total_ok": same_n, "identical_counts": exact,
           "mean_depth_diff": sum(diffs) / max(len(diffs), 1), "max_abs_depth_diff": max(map(abs, diffs), default=0),
           "n_recounted": sum(k in result for k in bad), "n_bad": len(bad), "skipped": skipped}
    print(json.dumps(chk))
    json.dump(chk, open(f"{args.gate_dir}/recount_check.json", "w"), indent=1)

    out = f"{args.gate_dir}/fixed"
    os.makedirs(out, exist_ok=True)
    bad_set = set(bad)
    for f in files:
        with open(f"{out}/{os.path.basename(f)}", "w") as g:
            for i, r in enumerate(rows[f]):
                if (f, i) in bad_set:
                    if (f, i) in result:
                        c = result[(f, i)]
                        r = dict(r, depth_counts=c, n_counted=sum(c), recounted=True)
                    else:  # text did not round-trip: keep the depth mix of the inflated counts, rescaled to n_tokens
                        k = r["n_tokens"] / max(r["n_counted"], 1)
                        c = [x * k for x in r["depth_counts"]]
                        r = dict(r, depth_counts=c, n_counted=r["n_tokens"], rescaled=True)
                    r["forward_passes"] = sum((d + 1) * x for d, x in enumerate(c))
                    r["mean_depth"] = r["forward_passes"] / max(r["n_counted"], 1)
                g.write(json.dumps(r) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
