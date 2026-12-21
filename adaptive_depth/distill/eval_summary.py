#!/usr/bin/env python3
"""Summarize one checkpoint's exit-gate eval (exit_gate_sweep.py output) per (mode, q) and split; log to W&B.

Accuracy = mean over problems of the per-problem pass rate. Depth = total forward passes / total tokens.
Truncated = share of answers that hit the token limit. rep4 = share of repeated word 4-grams in the last 3,000
characters (about 0.1 normal text, near 1 a loop; same metric as the exit-gate report).

    python adaptive_depth/distill/eval_summary.py --eval_dir <run>/eval/step_40 --step 40 \
        --groups overfit32 [--wandb_run <id> --wandb_project ouro-to-fair-distill]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "dapo480_split.json")


def rep4(text):
    w = text[-3000:].split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return 1 - len(set(g)) / max(len(g), 1)


def summarize(recs):
    by_pid = defaultdict(list)
    for r in recs:
        by_pid[r["pid"]].append(r["correct"])
    toks = sorted(r["n_tokens"] for r in recs)
    return {"acc": sum(sum(v) / len(v) for v in by_pid.values()) / len(by_pid),
            "depth": sum(r["forward_passes"] for r in recs) / max(sum(r["n_counted"] for r in recs), 1),
            "fwd": sum(r["forward_passes"] for r in recs) / len(recs),
            "truncated": sum(r["truncated"] for r in recs) / len(recs),
            "median_tokens": toks[len(toks) // 2], "rep4": sum(rep4(r["response"]) for r in recs) / len(recs),
            "n_problems": len(by_pid), "n_answers": len(recs)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--groups", default="overfit32", help="split keys to report separately (comma-separated)")
    p.add_argument("--wandb_project", default="ouro-to-fair-distill")
    p.add_argument("--wandb_run", default=None, help="W&B run id to log into (resumed); none = no W&B")
    args = p.parse_args()
    split = json.load(open(SPLIT))
    recs = [json.loads(l) for f in glob.glob(os.path.join(args.eval_dir, "samples*.jsonl")) for l in open(f)]
    out = {"step": args.step}
    for g in args.groups.split(","):
        keep = set(split[g])
        cells = defaultdict(list)
        for r in recs:
            if r["pid"] in keep:
                cells[(r["mode"], r["q"])].append(r)
        for (mode, q), rs in sorted(cells.items()):
            for k, v in summarize(rs).items():
                out[f"{g}/{mode}/q{q}/{k}"] = v
    json.dump(out, open(os.path.join(args.eval_dir, "summary.json"), "w"), indent=1)
    for k, v in out.items():
        if k.endswith("/acc") or k.endswith("/depth") or k.endswith("/truncated"):
            print(f"{k:45s} {v:.3f}")
    if args.wandb_run:
        import wandb
        run = wandb.init(project=args.wandb_project, id=args.wandb_run, resume="allow")
        run.define_metric("eval_step")
        run.define_metric("*", step_metric="eval_step")
        run.log({**{k: v for k, v in out.items() if k != "step"}, "eval_step": args.step})
        run.finish()


if __name__ == "__main__":
    main()
