#!/usr/bin/env python3
"""Accuracy vs average depth for several evals (fair_impl curves over q) + the base model's ouro_impl.

    python adaptive_depth/distill/plot_depth_acc_runs.py --out plot.png \
        "scale2000 step 1000=<run>/eval/step_1000" "mixA step 300=<run>/eval/step_300" ...
The ouro_impl reference is read from --base (an eval dir with select mode, default scale2000 step_0).
"""
import argparse
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plot_depth_acc import load  # noqa: E402
from plot_eval_steps import point  # noqa: E402

BASE = "/path/to/runs/distill/runs/scale2000-n32/eval/step_0"


def load_all(d):
    """an eval dir <run>/eval/step_N merged with the extra-threshold evals of the same step (eval_q0, eval_q0sel,
    eval_more), each (mode, q) used only once it covers as many problems as the main eval"""
    t = load(d)
    full = max(len(v) for v in t.values())
    run, step = d.rsplit("/eval/", 1)
    for extra in ("eval_q0", "eval_q0sel", "eval_more"):
        for k, v in load(f"{run}/{extra}/{step}").items():
            if len(v) == full:
                t[k] = v
    return t, full


def fixed_depth(d, full):
    """<run>/eval_fixed/step_N/k{d}: engine with d loops, every token runs all d -> [(k, acc, depth)]"""
    out = []
    for kd in sorted(glob.glob(f"{d}/k*")):
        v = load(kd)[("real", 1.0)]
        if len(v) == full:
            out.append((int(kd.rsplit("k", 1)[1]), *point(v)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+", help="label=eval dir, or label|color=eval dir")
    ap.add_argument("--max_q", type=float, default=0.5)
    ap.add_argument("--label_qs", default="0.01,0.05,0.2,0.5", help="q values labeled on the plot ('all' = every point)")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--fixed", default=None, help="eval_fixed/step_N dir: fixed-depth baseline (k=4 from --base q=1)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    labeled = (lambda q: True) if args.label_qs == "all" else (lambda q: q in {float(x) for x in args.label_qs.split(",")})
    avail = lambda t, mode: sorted(q for m, q in t if m == mode and q <= args.max_q)  # noqa: E731
    fig, ax = plt.subplots(figsize=(7, 6.2))
    for i, e in enumerate(args.evals):
        label, d = e.split("=", 1)
        label, _, color = label.partition("|")  # optional "label|color"
        t, _ = load_all(d)
        qs = avail(t, "real")
        pts = [point(t[("real", q)]) for q in qs]
        line, = ax.plot([p[1] for p in pts], [p[0] for p in pts], "o-", ms=4, label=f"fair_impl, {label}",
                        color=color or None)
        for q, p in zip(qs, pts):
            if labeled(q):
                ax.annotate(f"q={q:g}", (p[1], p[0]), textcoords="offset points", fontsize=7, color=line.get_color(),
                            xytext=(-14, 6) if i % 2 else (4, -10))
        print(label, [(q, round(a, 1), round(b, 2)) for q, (a, b) in zip(qs, pts)])
    t, full = load_all(args.base)
    qs = avail(t, "select")
    pts = [point(t[("select", q)]) for q in qs]
    ax.plot([p[1] for p in pts], [p[0] for p in pts], "s--", ms=4, color="red", label="ouro_impl (untrained)")
    for q, p in zip(qs, pts):
        if labeled(q):
            ax.annotate(f"q={q:g}", (p[1], p[0]), textcoords="offset points", xytext=(4, 4), fontsize=8, color="red")
    print("ouro_impl", [(q, round(a, 1), round(b, 2)) for q, (a, b) in zip(qs, pts)])
    if args.fixed:
        fx = fixed_depth(args.fixed, full) + [(4, *point(t[("real", 1.0)]))]
        ax.plot([f[2] for f in fx], [f[1] for f in fx], "D:", ms=5, color="black",
                label="fixed depth (untrained): every token runs k loops")
        for k, a, dep in fx:
            ax.annotate(f"k={k}", (dep, a), textcoords="offset points", xytext=(5, -3), fontsize=8)
        print("fixed", [(k, round(a, 1), round(dep, 2)) for k, a, dep in fx])
    ax.set_xlabel("average_depth")
    ax.set_ylabel("accuracy (80 held-out problems)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
