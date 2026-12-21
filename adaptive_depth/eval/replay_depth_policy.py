#!/usr/bin/env python3
"""Score a depth-policy checkpoint on DAPO-512 without new generation.

Every problem of DAPO-512 has 4 samples at each depth k = 1..4 from the base-model sweep. A policy that sends
problem x to depth k (or mixes depths with pi(k|x)) gets that problem's mean correctness and mean forward
passes (tokens x k) at k; reward = correct - lambda * fwd / (4 * 16384), as in training.

    python adaptive_depth/eval/replay_depth_policy.py --ckpt <run>/depth_policy/step_25.pt --out <json>
    python adaptive_depth/eval/replay_depth_policy.py --summary <run>/depth_policy/replay   # table of all results
Policy kinds: the fine-tuned model policy (depth_policy_model.py, needs a GPU) and the linear head
(depth_policy.py, --features). Reported: greedy (argmax) and sampled (pi-weighted) accuracy, forward passes,
reward; the fixed depths; the oracle; accuracy against the fixed-depth hull; depth shares, overall and on
hard-but-solvable problems (p3 >= 0.5, p2 <= 0.25) and problems unsolved at every depth.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

SWEEP = "/path/to/runs/eval/depth-sweep/ouro1.4b-thinking-base-dapo17k-eval512"
PROBLEMS = "/path/to/data/math_train/dapo17k_eval512.jsonl"
BASE_MODEL = "/path/to/models/Ouro-1.4B-Thinking"
DEPTHS = [1, 2, 3, 4]
NORM = 4 * 16384


def load_eval(sweeps=(SWEEP,)):
    """P[x, k] = mean correctness, F[x, k] = mean forward passes of the answers pooled over the sweep dirs."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in [f for d in sweeps for f in glob.glob(f"{d}/k*/samples.shard*.jsonl")]:
        for line in open(f):
            r = json.loads(line)
            acc[r["pid"]][r["k"]].append((float(r["correct"]), r["n_tokens"] * r["k"]))
    rows = [json.loads(l) for l in open(PROBLEMS)]
    rows = [r for r in rows if all(k in acc.get(r["unique_id"], {}) for k in DEPTHS)]
    P = np.array([[np.mean([x[0] for x in acc[r["unique_id"]][k]]) for k in DEPTHS] for r in rows])
    F = np.array([[np.mean([x[1] for x in acc[r["unique_id"]][k]]) for k in DEPTHS] for r in rows])
    return [r["problem"] for r in rows], P, F, [r["unique_id"] for r in rows]


def hull_acc(fwd, P, F):
    """Upper concave envelope of the fixed-depth (forward passes, accuracy) points at fwd."""
    pts = sorted(zip(F.mean(0), P.mean(0)))
    env = []
    for p in pts:
        while len(env) >= 2 and (env[-1][1] - env[-2][1]) * (p[0] - env[-2][0]) <= \
                (p[1] - env[-2][1]) * (env[-1][0] - env[-2][0]):
            env.pop()
        env.append(p)
    xs, ys = zip(*env)
    return float(np.interp(fwd, xs, ys))


def score(q, P, F, lam):
    acc, fwd = float((q * P).sum(1).mean()), float((q * F).sum(1).mean())
    return {"acc": acc, "fwd": fwd, "reward": acc - lam * fwd / NORM, "hull_acc": hull_acc(fwd, P, F),
            "share": [float(x) for x in q.mean(0)]}


def policy_probs(args, problems):
    state = torch.load(args.ckpt, weights_only=False)
    state = state.get("policy", state)
    if state.get("kind") == "model":
        from adaptive_depth.common.depth_policy_model import DepthPolicyModel
        pol = DepthPolicyModel(args.model_path, depths=state["depths"], loops=int(state["loops"]))
        pol.load_state_dict(state)
        return torch.cat([pol.probs(problems[i:i + 64]) for i in range(0, len(problems), 64)]).numpy()
    from adaptive_depth.common.depth_policy import DepthPolicy
    pol = DepthPolicy([args.features], [PROBLEMS] + args.extra_problems, depths=state["depths"],
                      raw_features=state.get("raw_features", False))
    pol.load_state_dict(state)
    return pol.probs(pol.lookup(problems)).numpy()


def evaluate(args):
    problems, P, F, pids = load_eval()
    lam = args.lam
    R = P - lam * F / NORM
    q = policy_probs(args, problems)
    if list(q.shape) != [len(problems), len(DEPTHS)]:
        raise ValueError(f"policy must cover depths {DEPTHS}, got probabilities of shape {q.shape}")
    hard = (P[:, 2] >= 0.5) & (P[:, 1] <= 0.25)
    unsolved = P.max(1) == 0
    greedy = np.eye(len(DEPTHS))[q.argmax(1)]
    res = {"ckpt": args.ckpt, "lambda": lam, "problems": len(problems),
           "greedy": score(greedy, P, F, lam), "sampled": score(q, P, F, lam),
           "fixed": {f"k{k}": score(np.eye(4)[[j] * len(P)], P, F, lam) for j, k in enumerate(DEPTHS)},
           "oracle": score(np.eye(4)[R.argmax(1)], P, F, lam),
           "greedy_share_hard_but_solvable": [float(x) for x in greedy[hard].mean(0)], "n_hard": int(hard.sum()),
           "greedy_share_unsolved": [float(x) for x in greedy[unsolved].mean(0)], "n_unsolved": int(unsolved.sum()),
           "mean_entropy": float(-(q * np.log(np.clip(q, 1e-12, 1))).sum(1).mean())}
    if args.depth_map_out:  # greedy depth per problem, for a fresh-generation eval (depth_sweep.py --depth_map)
        os.makedirs(os.path.dirname(os.path.abspath(args.depth_map_out)), exist_ok=True)
        with open(args.depth_map_out, "w") as f:
            json.dump({pid: int(DEPTHS[j]) for pid, j in zip(pids, q.argmax(1))}, f)
    if args.sampled_depth_map_out:  # 4 depths per problem drawn from pi(k|x) (fixed seed), one per fresh sample
        rng = np.random.default_rng(1234)
        qq = q.astype(np.float64)
        qq /= qq.sum(1, keepdims=True)  # renormalize in float64: choice() rejects float32 rounding
        with open(args.sampled_depth_map_out, "w") as f:
            json.dump({pid: [int(DEPTHS[i]) for i in rng.choice(len(DEPTHS), size=4, p=row)]
                       for pid, row in zip(pids, qq)}, f)
    m = re.search(r"step_(\d+)", args.ckpt)
    res["step"] = int(m.group(1)) if m else None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    g = res["greedy"]
    print(f"{args.ckpt}: greedy acc {g['acc']:.3f} fwd {g['fwd']:,.0f} reward {g['reward']:+.3f} "
          f"(acc vs hull {100 * (g['acc'] - g['hull_acc']):+.1f} pts) share {np.round(g['share'], 2)}")


def summary(directory):
    res = [json.load(open(f)) for f in glob.glob(f"{directory}/*.json") if "depths" not in os.path.basename(f)]
    res.sort(key=lambda r: (r["step"] is None, r["step"] or 0, r["ckpt"]))
    if not res:
        print("no results yet"); return
    r0 = res[0]
    lines = [f"DAPO-512 replay, lambda = {r0['lambda']} ({r0['problems']} problems; 4 samples per depth)", "",
             "| policy | acc | fwd / answer | reward | acc vs hull | share k=1/2/3/4 | hard-but-solvable k=1/2/3/4 | entropy |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda s: "/".join(f"{x:.2f}" for x in s)
    for name, s in [*[(k, v) for k, v in r0["fixed"].items()], ("oracle", r0["oracle"])]:
        lines.append(f"| {name} | {s['acc']:.3f} | {s['fwd']:,.0f} | {s['reward']:+.3f} | "
                     f"{100 * (s['acc'] - s['hull_acc']):+.1f} | {fmt(s['share'])} | | |")
    for r in res:
        label = f"step {r['step']}" if r["step"] is not None else os.path.basename(r["ckpt"])
        for mode in ("greedy", "sampled"):  # greedy is meaningless while the policy is near uniform
            g = r[mode]
            hard = fmt(r["greedy_share_hard_but_solvable"]) if mode == "greedy" else ""
            ent = f"{r['mean_entropy']:.3f}" if mode == "greedy" else ""
            lines.append(f"| {label} ({mode}) | {g['acc']:.3f} | {g['fwd']:,.0f} | {g['reward']:+.3f} | "
                         f"{100 * (g['acc'] - g['hull_acc']):+.1f} | {fmt(g['share'])} | {hard} | {ent} |")
    text = "\n".join(lines)
    print(text)
    with open(f"{directory}/summary.md", "w") as f:
        f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--model_path", default=BASE_MODEL)
    ap.add_argument("--features", default="/path/to/runs/probe/depth-policy/"
                                           "features_train4000_eval512.npz", help="for linear-head checkpoints")
    ap.add_argument("--extra_problems", nargs="*", default=["/path/to/data/math_train/dapo17k_train4000.jsonl"])
    ap.add_argument("--summary", help="directory of result JSONs: print and write summary.md")
    ap.add_argument("--depth_map_out", help="write the greedy depth of every DAPO-512 problem (JSON {unique_id: k})")
    ap.add_argument("--sampled_depth_map_out", help="write 4 depths per problem sampled from the policy")
    args = ap.parse_args()
    if args.summary:
        summary(args.summary)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
