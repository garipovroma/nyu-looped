#!/usr/bin/env python3
"""Simple plot: DAPO-480 accuracy vs mean forward passes per answer for fixed depth, fair exit gate, Ouro exit gate.

    python adaptive_depth/analysis/exit_gate_simple_plot.py <gate_dir>/fixed --out plot.png
"""
import argparse
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from exit_gate_plot import SWEEPS, keep_pids, table  # noqa: E402


def point(per_pid, pids, x="fwd"):
    acc = np.mean([np.mean([x_[0] for x_ in per_pid[p]]) for p in pids])
    if x == "depth":  # token-weighted: all forward passes / all generated tokens
        return sum(a[1] for p in pids for a in per_pid[p]) / sum(a[2] for p in pids for a in per_pid[p]), acc
    return np.mean([np.mean([a[1] for a in per_pid[p]]) for p in pids]), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate_dir")
    ap.add_argument("--out", default="exit_gate_simple.png")
    ap.add_argument("--x", choices=["fwd", "depth"], default="fwd")
    ap.add_argument("--switch_dir", default=None, help="depth-switch sweep dir: adds one point per schedule")
    ap.add_argument("--no_gate", action="store_true", help="leave out fair_impl / ouro_impl")
    args = ap.parse_args()
    pids = keep_pids()
    fixed = table([json.loads(l) for d in SWEEPS for f in glob.glob(f"{d}/k*/samples.shard*.jsonl") for l in open(f)],
                  lambda r: r["k"])
    gate = table([json.loads(l) for f in glob.glob(f"{args.gate_dir}/samples*.jsonl") for l in open(f)],
                 lambda r: (r["mode"], r["q"]))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    lines = {"fixed_depth": [(point(fixed[k], pids, args.x), f"k={k}") for k in sorted(fixed)]}
    if not args.no_gate:
        lines |= {
             "fair_impl": [(point(gate[key], pids, args.x), f"q={key[1]:g}") for key in sorted(gate) if key[0] == "real"],
             "ouro_impl": [(point(gate[key], pids, args.x), f"q={key[1]:g}") for key in sorted(gate) if key[0] == "select"]}
    for name, pts in lines.items():
        # keep k / q order (fair q=0.2 uses more compute than q=0.5: long truncated answers)
        x = [p[0][0] for p in pts]; y = [100 * p[0][1] for p in pts]
        ax.plot(x, y, "o-", label=name)
        for xi, yi, (_, lab) in zip(x, y, pts):
            ax.annotate(lab, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=8)
        print(name, [(lab, round(p[0], 2), round(100 * p[1], 1)) for p, lab in pts])
    if args.switch_dir:
        sw = table([json.loads(l) for f in glob.glob(f"{args.switch_dir}/samples*.jsonl") for l in open(f)],
                   lambda r: r["mode"])
        for name, marker in (("switch3to2", "^"), ("switch2to3", "v")):
            if name in sw:
                (x, y) = point(sw[name], pids, args.x)
                ax.plot([x], [100 * y], marker, ms=10, label=f"fair_impl {name[6]}→{name[-1]} at half k=3 length")
                print(name, round(x, 2), round(100 * y, 1))
    ax.set_xlabel("average_depth" if args.x == "depth" else "mean_forward_passes")
    ax.set_ylabel("DAPO-480 accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
