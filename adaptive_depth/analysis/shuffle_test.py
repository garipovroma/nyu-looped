#!/usr/bin/env python3
"""Shuffle test: does the depth policy match depths to specific problems, or only to their difficulty?

For every checkpoint, pi(k|x) on DAPO-512 (cached by adaptive_depth/eval/policy_lambda_sweep.py) is shuffled across
problems -- problem x gets the policy output of another problem x' -- and scored like the lambda sweep: accuracy of
the re-priced curve (argmax_k log pi - beta * fwd_k / NORM over beta) at fixed k=2's compute, minus the fixed-depth
hull. Shuffles:
  none                     the policy as is
  within difficulty x len  x' has the same number of correct answers at k=4 (out of 16) and the same length tercile
                           (mean tokens at k=4)
  within difficulty        x' has the same number of correct answers at k=4
  global                   any x'
A gain that survives the within-difficulty shuffle needs only difficulty; the part lost there is what the policy knows
about the problem beyond difficulty. The global shuffle keeps only the overall mix of depths. Band: 2.5-97.5
percentile over --n_perm shuffles. Difficulty and length come from the same 16 answers that score the curve.

    python adaptive_depth/analysis/shuffle_test.py --runs <run dir> [...] --out_dir reports/figures/shuffle_test
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "adaptive_depth", "eval"))
from policy_lambda_sweep import (BETAS, BLUES, DEPTHS, GREEN, ORANGE, hull, load_answers, run_label,  # noqa: E402
                                 style, upper_bound_curve)
from replay_depth_policy import NORM, SWEEP, load_eval  # noqa: E402

INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
SCHEMES = [("none", "no shuffle", INK), ("diff_len", "shuffled within difficulty x length", "#1c5cab"),
           ("diff", "shuffled within difficulty", "#5598e7"), ("global", "shuffled globally", "#eb6834")]
BETA_GRID = BETAS[::3]


def gain_at(logq, P, F, x, env):
    """Accuracy of the re-priced curve at compute x, minus the fixed-depth hull."""
    fbar = F.mean(0)
    ks = (logq[None] - BETA_GRID[:, None, None] * fbar / NORM).argmax(2)  # (betas, problems)
    idx = np.arange(len(P))
    fw, ac = F[idx, ks].mean(1), P[idx, ks].mean(1)
    o = np.argsort(fw)
    return np.interp(x, fw[o], ac[o]) - np.interp(x, env[:, 0], env[:, 1])


def acc_curve(logq, P, F, xg):
    """Accuracy of the re-priced curve on the compute grid xg (nan outside the curve's compute range)."""
    ks = (logq[None] - BETA_GRID[:, None, None] * F.mean(0) / NORM).argmax(2)
    idx = np.arange(len(P))
    fw, ac = F[idx, ks].mean(1), P[idx, ks].mean(1)
    o = np.argsort(fw)
    return np.where((xg >= fw.min()) & (xg <= fw.max()), np.interp(xg, fw[o], ac[o]), np.nan)


def permutation(groups, rng):
    """Random permutation of the problems that only swaps problems within the same group."""
    perm = np.arange(len(groups))
    for g in np.unique(groups):
        m = np.flatnonzero(groups == g)
        perm[m] = rng.permutation(m)
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_perm", type=int, default=100)
    ap.add_argument("--sweeps", nargs="+", default=[SWEEP, SWEEP + "-seed1"])
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, P, F, pids = load_eval(args.sweeps)
    n_k4 = np.rint(P[:, 3] * 16).astype(int)
    tok = F[:, 3] / 4
    terc = np.digitize(tok, np.percentile(tok, [100 / 3, 200 / 3]))
    groups = {"none": None, "diff_len": n_k4 * 3 + terc, "diff": n_k4, "global": np.zeros(len(P), int)}
    env = hull(F.mean(0), P.mean(0))
    x = F.mean(0)[1]  # fixed k=2's compute
    rng = np.random.default_rng(0)

    results = {}
    for run in args.runs:
        cache = os.path.join(run, "depth_policy", "lambda_sweep")
        steps = sorted(int(re.findall(r"probs_step_(\d+)", f)[0]) for f in glob.glob(f"{cache}/probs_step_*.npy"))
        label = run_label(run)[0]
        res = {}
        for s in steps:
            logq = np.log(np.clip(np.load(f"{cache}/probs_step_{s}.npy"), 1e-300, 1))
            res[s] = {}
            for key, g in groups.items():
                if g is None:
                    res[s][key] = {"gain": float(gain_at(logq, P, F, x, env))}
                    continue
                v = np.array([gain_at(logq[permutation(g, rng)], P, F, x, env) for _ in range(args.n_perm)])
                res[s][key] = {"gain": float(v.mean()), "band": [float(a) for a in np.percentile(v, [2.5, 97.5])]}
            print(f"{label} step {s}: " + ", ".join(f"{k} {100 * v['gain']:+.1f}" for k, v in res[s].items()),
                  flush=True)
        results[label] = res

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "shuffle_test.json"), "w") as f:
        json.dump({"budget_fwd": float(x), "n_perm": args.n_perm, "runs": results}, f, indent=1)

    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 4.6), dpi=160, sharey=True,
                             squeeze=False, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    for ax, (label, res) in zip(axes[0], results.items()):
        style(ax)
        ax.axhline(0, color=MUTED, lw=1)
        steps = sorted(res)
        ends = []
        for key, name, color in SCHEMES:
            y = np.array([res[s][key]["gain"] for s in steps]) * 100
            if key != "none":
                b = np.array([res[s][key]["band"] for s in steps]) * 100
                ax.fill_between(steps, b[:, 0], b[:, 1], color=color, alpha=0.15, lw=0)
            ax.plot(steps, y, color=color, lw=2, marker="o", ms=3, label=name)
            ends.append([y[-1], name.replace("shuffled ", ""), color])
        ends.sort(key=lambda e: e[0])
        for i in range(1, len(ends)):  # keep end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.9)
        for y, name, color in ends:
            ax.annotate(name, (steps[-1], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                        color=INK)
        ax.set_xlim(-5, steps[-1] * 1.32)
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= steps[-1]])
        ax.set_title(label, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("training step (0 = random init)", color=MUTED)
    axes[0, 0].set_ylabel("accuracy gain over fixed-depth hull\nat k=2 compute (points)", color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False,
               fontsize=8, labelcolor=INK)
    fig.suptitle("Shuffle test: does the gain survive when decisions are swapped between problems of the same "
                 f"difficulty? (band: {args.n_perm} shuffles)", x=0.01, ha="left", color=INK, fontsize=10)
    out = os.path.join(args.out_dir, "shuffle_test.png")
    fig.savefig(out, facecolor=SURFACE)
    print("wrote", out)

    # Accuracy vs compute for each run's last checkpoint, in the style of the lambda sweep's _all plot: the policy's
    # re-priced curve and the mean curve over the shuffles (band: 2.5-97.5 percentile).
    from matplotlib.ticker import FuncFormatter
    fx, fy = F.mean(0), P.mean(0)
    A, FA = load_answers(args.sweeps, pids)
    orc = upper_bound_curve(A, FA)
    xg = np.linspace(fx.min(), fx.max(), 300)
    colors = {"none": BLUES[-1], "diff_len": BLUES[4], "diff": BLUES[0], "global": ORANGE}
    for run in args.runs:
        cache = os.path.join(run, "depth_policy", "lambda_sweep")
        label = run_label(run)[0]
        s = max(results[label])
        logq = np.log(np.clip(np.load(f"{cache}/probs_step_{s}.npy"), 1e-300, 1))
        fig, ax = plt.subplots(figsize=(9, 6), dpi=160)
        fig.patch.set_facecolor(SURFACE); style(ax)
        for key, name, _ in SCHEMES:
            if groups[key] is None:
                ax.plot(xg, acc_curve(logq, P, F, xg), color=colors[key], lw=1.8, zorder=5,
                        label=f"policy, step {s}")
                continue
            c = np.array([acc_curve(logq[permutation(groups[key], rng)], P, F, xg) for _ in range(args.n_perm)])
            lo, hi = np.nanpercentile(c, [2.5, 97.5], axis=0)
            ax.fill_between(xg, lo, hi, color=colors[key], alpha=0.18, lw=0, zorder=3)
            ax.plot(xg, np.nanmean(c, 0), color=colors[key], lw=1.6, zorder=4, label=f"policy, {name}")
        hl = hull(fx, fy)
        ax.plot(hl[:, 0], hl[:, 1], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2,
                label="fixed depth k=1..4 and their hull (random mix)")
        ax.plot(*orc.T, color=GREEN, lw=1.8, zorder=4, label=f"upper bound: best depth per problem, picked on the other {A.shape[2] - 1} answers")
        ax.scatter(fx, fy, color=INK, s=28, zorder=6, edgecolor=SURFACE, lw=1)
        for k, (a, b) in zip(DEPTHS, zip(fx, fy)):
            ax.annotate(f"k={k}", (a, b), xytext=(5, -11), textcoords="offset points", color=INK, fontsize=8)
        ax.set_xlabel("forward passes per answer (tokens x loops)", color=MUTED)
        ax.set_ylabel("accuracy on DAPO-512 (replay, 16 samples per depth)", color=MUTED)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.set_title(f"Shuffle test: policy decisions swapped between problems ({label}, {args.n_perm} shuffles)",
                     loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
        fig.tight_layout()
        parts = os.path.basename(run.rstrip("/")).split("_")
        out = os.path.join(args.out_dir, f"shuffle_test_curves_{parts[1]}_{parts[-1]}.png")
        fig.savefig(out, facecolor=SURFACE); plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
