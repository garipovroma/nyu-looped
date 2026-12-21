#!/usr/bin/env python3
"""Accuracy check of the per-token depth generation path (ouro_token_depth.py) against plain fixed-depth vLLM.

Same sampling as training (temperature 1.0, top_p 0.7, 16,384 new tokens), on problems from
dapo17k_table_new3904 (training distribution; their 16-answer fixed-depth table is the reference).
One mode per process (vLLM does not free an engine within a process):

  plain   unpatched vLLM, model set to --k loops
  force   patched engine, every position forced to --k loops (tok_force)
  scatter patched engine, --k everywhere except a fraction --frac of generated tokens at --scatter_depth
          (add --select for select semantics: all loops' K/V computed, depth only picks the output loop)
  policy  patched engine, token head with frozen bias calibrated to pi(k) = --init_prob (as in run 2)

--eager turns CUDA graphs off. Writes <out>/<mode>[_eager].jsonl and prints accuracy / truncation.
"""
import argparse
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "adaptive_depth", "eval"))
MODEL = "/path/to/models/Ouro-1.4B-Thinking"
MAX_NEW = 16384


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plain", "force", "scatter", "policy"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n_problems", type=int, default=64)
    ap.add_argument("--n_samples", type=int, default=4)
    ap.add_argument("--init_prob", type=float, default=0.98)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--scatter_depth", type=int, default=2)
    ap.add_argument("--frac", type=float, default=0.014)
    ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.select:
        os.environ["OURO_TOK_SELECT"] = "1"

    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from common import build_prompt, grade, load_problems, make_depth_model_dir

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    rows = load_problems("dapo17k_table_new3904", limit=args.n_problems, subset_seed=0)
    prompts = [build_prompt(r["problem"], tok) for r in rows]

    common_kw = dict(tokenizer=MODEL, trust_remote_code=True, dtype="bfloat16", gpu_memory_utilization=0.85,
                     max_model_len=MAX_NEW + 1024, enable_prefix_caching=False, enforce_eager=args.eager, seed=0)
    if args.mode == "plain":
        llm = LLM(model=make_depth_model_dir(MODEL, args.k, args.out), **common_kw)
    else:
        from adaptive_depth.common import ouro_token_depth as otd
        otd.patch_vllm()
        llm = LLM(model=MODEL, **common_kw)
        if args.mode == "policy":
            from adaptive_depth.common.token_depth_policy import TokenDepthPolicy
            pol = TokenDepthPolicy(MODEL, device="cuda:0", init_depth=args.k, init_prob=args.init_prob)
            calib = [torch.tensor(tok(p, add_special_tokens=False).input_ids) for p in prompts]
            print("calibrate:", pol.calibrate(calib), flush=True)
            head = pol.head_payload()
            otd.set_head(head["W"], head["b"])
            del pol
            torch.cuda.empty_cache()

    inputs, sps, meta = [], [], []
    for i, r in enumerate(rows):
        for s in range(args.n_samples):
            j = len(inputs)
            sp = SamplingParams(temperature=1.0, top_p=0.7, max_tokens=MAX_NEW, seed=10_000 + j)
            if args.mode == "force":
                sp.extra_args = {"tok_force": args.k, "tok_slot": j}
            elif args.mode == "scatter":
                sp.extra_args = {"tok_force": args.k, "tok_slot": j, "tok_seed": 20_000 + j,
                                 "tok_scatter": [args.scatter_depth, args.frac]}
            elif args.mode == "policy":
                sp.extra_args = {"tok_policy": True, "tok_slot": j, "tok_seed": 20_000 + j}
            inputs.append(prompts[i]); sps.append(sp); meta.append((i, s))
    if args.mode != "plain":
        otd.clear_records()
    res = llm.generate(inputs, sps)
    gens = [list(o.outputs[0].token_ids) for o in res]
    recs = otd.read_records(range(len(gens)), [len(g) for g in gens]) if args.mode != "plain" else None

    name = args.mode + ("_eager" if args.eager else "")
    if args.mode == "scatter":
        name = f"scatter_k{args.scatter_depth}_f{args.frac}_" + ("select" if args.select else "real") + ("_eager" if args.eager else "")
    out_rows = []
    with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
        for j, (o, g, (i, s)) in enumerate(zip(res, gens, meta)):
            text = o.outputs[0].text
            gr = grade(text, rows[i]["answer"])
            row = {"mode": name, "pid": rows[i]["unique_id"], "sample": s, "n_tokens": len(g),
                   "truncated": len(g) >= MAX_NEW, "correct": gr["correct"], "pred": gr["extracted_pred"]}
            if recs is not None:
                d = recs[j]
                row["depth_shares"] = [float((d == k).mean()) if len(d) else 0.0 for k in (1, 2, 3, 4)]
            out_rows.append(row)
            f.write(json.dumps(row) + "\n")
    acc = np.mean([r["correct"] for r in out_rows])
    tr = np.mean([r["truncated"] for r in out_rows])
    ln = np.mean([r["n_tokens"] for r in out_rows])
    extra = ""
    if recs is not None:
        allr = np.concatenate([r for r in recs if len(r)])
        extra = f" depth shares {[round(float((allr == k).mean()), 4) for k in (1, 2, 3, 4)]}"
    summary = {"mode": name, "n": len(out_rows), "acc": float(acc), "trunc": float(tr), "mean_len": float(ln)}
    json.dump(summary, open(os.path.join(args.out, f"{name}.summary.json"), "w"))
    print(f"RESULT {name}: acc {acc:.3f} trunc {tr:.3f} len {ln:.0f} n {len(out_rows)}{extra}", flush=True)


if __name__ == "__main__":
    main()
