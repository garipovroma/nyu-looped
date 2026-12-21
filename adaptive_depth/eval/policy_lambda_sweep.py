#!/usr/bin/env python3
"""Accuracy-vs-compute curve of each depth-policy checkpoint, by re-pricing compute at test time.

A policy trained with entropy bonus tau on reward r = correct - lam_train * fwd / NORM approaches
pi(k|x) ~ exp(Q(x, k) / tau), so tau * log pi(k|x) estimates the expected reward of depth k up to a per-problem
constant. Re-pricing compute to lam adds (lam_train - lam) * fwd_k / NORM, and the best depth becomes

    k*(x; beta) = argmax_k  log pi(k|x) - beta * fwd_k / NORM,      beta = (lam - lam_train) / tau.

fwd_k is the mean forward passes per answer at depth k over DAPO-512 (one number per depth: the policy has no
per-problem length estimate). Sweeping beta traces one curve per checkpoint, and the curve does not depend on tau
(tau only maps beta back to lam). Each point is scored by replay: problem x at depth k gets the mean correctness
and forward passes of its 4 base-model samples at k (adaptive_depth/eval/replay_depth_policy.py). The policy never
saw DAPO-512, so this is an unbiased (if noisy) estimate. Baselines: the fixed depths k = 1..4 and their upper
hull (a random per-problem mix of two fixed depths, which needs no knowledge of the problem), and the random-init
policy re-priced the same way. Upper bound: a depth picked per problem from its replay answers, leave-one-out (picked
on n-1 answers per depth, scored on the held-out one, so its own luck cannot inflate it), plus the fixed depths.

    # GPU: pi(k|x) for every checkpoint of each run (cached in <run>/depth_policy/lambda_sweep/), then plots
    python adaptive_depth/eval/policy_lambda_sweep.py --runs <run dir> [<run dir> ...] --out_dir reports/figures/...
    # CPU only: plots from the cached probabilities
    python adaptive_depth/eval/policy_lambda_sweep.py --runs ... --out_dir ... --no_compute
    # 16 answers per (problem, depth) instead of 4: pool the seed-1 sweep
    python adaptive_depth/eval/policy_lambda_sweep.py --runs ... --out_dir ... --no_compute --sweeps <SWEEP> <SWEEP>-seed1
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_depth_policy import BASE_MODEL, DEPTHS, NORM, SWEEP, load_eval  # noqa: E402

INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
ORANGE = "#eb6834"
GREEN = "#1e8a5a"
BLUES = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# beta grid: 0 plus +-10^(-2..4), dense enough that every switch point between depths is resolved
BETAS = np.concatenate([-np.logspace(4, -2, 600), [0.0], np.logspace(-2, 4, 600)])
INIT_SEED, INIT_STD = 42, 0.02  # grpo_train.py --seed 42, --depth_policy_model_init_std 0.02


def ckpt_step(path):
    return int(re.findall(r"step_(\d+)\.pt$", path)[0])


def compute_probs(run_dir, problems, init):
    """pi(k|x) on DAPO-512 for every step_N.pt of the run (and the random init) not cached yet."""
    import torch
    from adaptive_depth.common.depth_policy_model import DepthPolicyModel
    cache = os.path.join(run_dir, "depth_policy", "lambda_sweep")
    os.makedirs(cache, exist_ok=True)
    todo = [(ckpt_step(p), p) for p in glob.glob(f"{run_dir}/depth_policy/step_*.pt")]
    if init:
        todo.append((0, None))
    todo = [(s, p) for s, p in sorted(todo) if not os.path.exists(f"{cache}/probs_step_{s}.npy")]
    if not todo:
        return
    pol = DepthPolicyModel(BASE_MODEL, depths=DEPTHS, loops=1, seed=INIT_SEED, init_std=INIT_STD,
                           grad_checkpointing=False)
    init_state = {k: v.detach().clone() for k, v in pol.out.state_dict().items()}
    base_state = {k: v.detach().clone() for k, v in pol.backbone.state_dict().items()}
    for step, path in todo:
        if path is None:  # the run's starting point: base backbone + the seeded random head
            pol.backbone.load_state_dict(base_state)
            pol.out.load_state_dict(init_state)
        else:
            state = torch.load(path, weights_only=False, map_location="cpu")
            pol.load_state_dict(state.get("policy", state))
        with torch.no_grad():
            q = torch.cat([pol.probs(problems[i:i + 64]) for i in range(0, len(problems), 64)]).double().numpy()
        np.save(f"{cache}/probs_step_{step}.npy", q)
        print(f"{run_dir}: step {step} done, mean pi {q.mean(0).round(3)}", flush=True)


def hull(xs, ys):
    """Upper concave envelope of points (x, y), as sorted vertices."""
    env = []
    for p in sorted(zip(xs, ys)):
        while len(env) >= 2 and (env[-1][1] - env[-2][1]) * (p[0] - env[-2][0]) <= \
                (p[1] - env[-2][1]) * (env[-1][0] - env[-2][0]):
            env.pop()
        env.append(p)
    return np.array(env)


def curve(logq, P, F, fbar):
    """(fwd, acc, beta) of the re-priced argmax policy for every beta, duplicates dropped."""
    pts = {}
    for b in BETAS:
        k = (logq - b * fbar / NORM).argmax(1)
        key = tuple(k)
        if key not in pts:
            idx = np.arange(len(P))
            pts[key] = (F[idx, k].mean(), P[idx, k].mean(), b)
    return np.array(sorted(pts.values()))


def load_answers(sweeps, pids):
    """Per-answer correctness and forward passes, (problems, depths, n) in the row order of pids, n = the fewest
    answers any (problem, depth) has."""
    import collections
    ans = collections.defaultdict(list)
    for f in sorted(f for d in sweeps for f in glob.glob(f"{d}/k*/samples.shard*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            ans[(r["pid"], r["k"])].append((float(r["correct"]), r["n_tokens"] * r["k"]))
    n = min(len(ans[(p, k)]) for p in pids for k in DEPTHS)
    a = np.array([[ans[(p, k)][:n] for k in DEPTHS] for p in pids])  # (problems, depths, n, 2)
    return a[..., 0], a[..., 1]


def upper_bound_curve(A, FA):
    """(fwd, acc) frontier of a per-problem depth choice, leave-one-out: for each answer j, problem x gets
    k(x) = argmax_k mean_{i != j} A[x,k,i] - mu * mean_{i != j} FA[x,k,i] (ties to the cheaper depth), and is scored
    with answer j at that depth; averaged over j, for every mu >= 0. Picking and scoring on the same answers would
    add the luck of the best-looking depth (about +4 points at k=4's compute with 16 answers). The fixed depths are
    added (a policy can always fall back to one), and the result is the upper hull (random mixes of neighbours)."""
    n = A.shape[2]
    idx = np.arange(len(A))
    sa, sf = A.sum(2), FA.sum(2)
    pts = set(zip(FA.mean((0, 2)), A.mean((0, 2))))
    for mu in np.concatenate([[0.0], np.logspace(-9, -2, 400)]):
        acc = fwd = 0.0
        for j in range(n):
            pl, fl = (sa - A[:, :, j]) / (n - 1), (sf - FA[:, :, j]) / (n - 1)
            k = (pl - mu * fl - 1e-12 * fl).argmax(1)
            acc += A[idx, k, j].mean()
            fwd += FA[idx, k, j].mean()
        pts.add((fwd / n, acc / n))
    xs, ys = zip(*pts)
    return hull(xs, ys)


def run_label(run_dir):
    lam = re.findall(r"-lam([\d.]+)-", os.path.basename(run_dir))
    ent = re.findall(r"-ent([\d.]+)", os.path.basename(run_dir))
    return f"lambda_train {lam[0] if lam else '?'}, entropy {ent[0] if ent else '?'}", \
        float(lam[0]) if lam else 1.0, float(ent[0]) if ent else None


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_run(run_dir, P, F, out_dir, n_boot, n_ans=4, bound=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    cache = os.path.join(run_dir, "depth_policy", "lambda_sweep")
    steps = sorted(int(re.findall(r"probs_step_(\d+)", f)[0]) for f in glob.glob(f"{cache}/probs_step_*.npy"))
    if not steps:
        print(f"{run_dir}: no probabilities cached"); return None
    label, lam_train, tau = run_label(run_dir)
    parts = os.path.basename(run_dir).split("_")
    tag = f"{parts[1]}_{parts[-1]}"  # data tag + job id
    fbar = F.mean(0)
    fx, fy = F.mean(0), P.mean(0)
    fenv = hull(fx, fy)
    curves = {s: curve(np.log(np.clip(np.load(f"{cache}/probs_step_{s}.npy"), 1e-300, 1)), P, F, fbar) for s in steps}

    # Budgets: fixed k=2's compute (between k1 and k3, where re-pricing sends problems to k=1) and the k3-k4
    # midpoint. (At fixed k=3's compute every curve passes through "all problems at k=3", so a gain there is 0.)
    # Gain = accuracy of the checkpoint's curve minus the fixed-depth hull, and minus the random-init curve, at the
    # same compute; 95% CI from a paired bootstrap over problems (curves and hull recomputed on each resample).
    budgets = {"k2 compute": fx[1], "k3-k4 midpoint": (fx[2] + fx[3]) / 2}
    rng = np.random.default_rng(0)
    assign = {s: np.stack([(np.log(np.clip(np.load(f"{cache}/probs_step_{s}.npy"), 1e-300, 1)) - b * fbar / NORM)
                           .argmax(1) for b in BETAS]) for s in steps}  # (betas, problems)

    def env_acc(ks, Pb, Fb, x):
        # the curve itself, interpolated in compute (no upper envelope: that would pick lucky betas)
        fw, ac = np.take_along_axis(Fb, ks.T, 1).mean(0), np.take_along_axis(Pb, ks.T, 1).mean(0)
        o = np.argsort(fw)
        return np.interp(x, fw[o], ac[o]) if fw.min() <= x <= fw.max() else np.nan

    def gains(idx):
        Pb, Fb = P[idx], F[idx]
        fenv_b = hull(Fb.mean(0), Pb.mean(0))
        xs = {"k2 compute": Fb.mean(0)[1], "k3-k4 midpoint": (Fb.mean(0)[2] + Fb.mean(0)[3]) / 2}
        out = {}
        for s in steps:
            for name, x in xs.items():
                a = env_acc(assign[s][:, idx], Pb, Fb, x)
                out[(s, name, "hull")] = a - np.interp(x, fenv_b[:, 0], fenv_b[:, 1])
                if 0 in steps:
                    out[(s, name, "init")] = a - env_acc(assign[0][:, idx], Pb, Fb, x)
        return out

    point = gains(np.arange(len(P)))
    boots = [gains(rng.integers(0, len(P), len(P))) for _ in range(n_boot)]
    stats = {s: {} for s in steps}
    for key, v in point.items():
        s, name, ref = key
        lo, hi = np.nanpercentile([b[key] for b in boots], [2.5, 97.5])
        stats[s][f"gain_vs_{ref}@{name}"] = {"gain": float(v), "ci95": [float(lo), float(hi)]}

    def fixed_layer(ax, labels=True):
        ax.plot(fenv[:, 0], fenv[:, 1], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.scatter(fx, fy, color=INK, s=28, zorder=5, edgecolor=SURFACE, lw=1)
        if labels:
            for k, (x, y) in zip(DEPTHS, zip(fx, fy)):
                ax.annotate(f"k={k}", (x, y), xytext=(5, -11), textcoords="offset points", color=INK, fontsize=8)

    kfmt = FuncFormatter(lambda v, _: f"{v / 1000:.0f}k")
    os.makedirs(out_dir, exist_ok=True)
    # 1) all checkpoints on one axis
    fig, ax = plt.subplots(figsize=(9, 6), dpi=160)
    fig.patch.set_facecolor(SURFACE); style(ax)
    trained = [s for s in steps if s > 0]
    cols = {s: BLUES[min(len(BLUES) - 1, int(round(i * (len(BLUES) - 1) / max(1, len(trained) - 1))))]
            for i, s in enumerate(trained)}
    if 0 in curves:
        c = curves[0]
        ax.plot(c[:, 0], c[:, 1], color=ORANGE, lw=1.4, zorder=3, label="random init (step 0), control")
    for s in trained:
        c = curves[s]
        ax.plot(c[:, 0], c[:, 1], color=cols[s], lw=1.6, zorder=4)
    last = trained[-1] if trained else None
    if last is not None:
        ax.annotate(f"step {last}", (curves[last][-1, 0], curves[last][-1, 1]), xytext=(4, 4),
                    textcoords="offset points", color=INK, fontsize=8)
    ax.plot([], [], color=BLUES[-1], lw=1.6, label=f"trained checkpoints, steps {trained[0]}-{last} (light to dark)"
            if trained else "")
    ax.plot([], [], color=MUTED, lw=1.2, ls=(0, (4, 3)), label="fixed depth k=1..4 and their hull (random mix)")
    if bound is not None:
        ax.plot(*bound.T, color=GREEN, lw=1.8, zorder=4,
                label=f"upper bound: best depth per problem, picked on the other {n_ans - 1} answers")
    fixed_layer(ax)
    ax.set_xlabel("forward passes per answer (tokens x loops)", color=MUTED)
    ax.set_ylabel(f"accuracy on DAPO-512 (replay, {n_ans} samples per depth)", color=MUTED)
    ax.xaxis.set_major_formatter(kfmt)
    ax.set_title(f"Depth policy re-priced at test time: one curve per checkpoint ({label})", loc="left",
                 color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    f_all = os.path.join(out_dir, f"lambda_sweep_{tag}_all.png")
    fig.savefig(f_all, facecolor=SURFACE); plt.close(fig)

    # 2) small multiples: each checkpoint vs fixed depths, zoomed to the k=2..k=4 region
    n = len(steps)
    ncol = min(4, n); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.8 * ncol, 3.4 * nrow), dpi=150, sharex=True, sharey=True,
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, s in zip(axes.flat, steps):
        style(ax)
        c = curves[s]
        fixed_layer(ax, labels=(s == steps[0]))
        if 0 in curves and s != 0:
            ax.plot(curves[0][:, 0], curves[0][:, 1], color=ORANGE, lw=1.0, alpha=0.7, zorder=3)
        for x in budgets.values():
            ax.axvline(x, color=GRID, lw=1.0, zorder=1)
        ax.plot(c[:, 0], c[:, 1], color=ORANGE if s == 0 else BLUES[5], lw=1.8, zorder=4)
        # where lambda = lambda_train lands (beta = 0)
        k0 = np.log(np.clip(np.load(f"{cache}/probs_step_{s}.npy"), 1e-300, 1)).argmax(1)
        ax.scatter([F[np.arange(len(P)), k0].mean()], [P[np.arange(len(P)), k0].mean()], s=30, color=INK,
                   marker="D", zorder=6)
        g = stats[s]["gain_vs_hull@k2 compute"]
        gi = stats[s].get("gain_vs_init@k2 compute")
        vs_init = f"\nvs init {100 * gi['gain']:+.1f} [{100 * gi['ci95'][0]:+.1f}, {100 * gi['ci95'][1]:+.1f}]" \
            if gi and s != 0 else ""
        ax.set_title(f"{'init (step 0)' if s == 0 else f'step {s}'}\nvs hull {100 * g['gain']:+.1f} "
                     f"[{100 * g['ci95'][0]:+.1f}, {100 * g['ci95'][1]:+.1f}]{vs_init}", loc="left", color=INK,
                     fontsize=8)
        ax.set_xlim(6000, 35000); ax.set_ylim(0, 0.72)
        ax.xaxis.set_major_formatter(kfmt)
    for ax in axes[-1]:
        ax.set_xlabel("forward passes / answer", color=MUTED, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy", color=MUTED, fontsize=8)
    fig.suptitle(f"Each checkpoint (blue) vs fixed depths (black points, dashed hull) and the random init (orange); "
                 f"{label}.\nTitle: accuracy gain in points at fixed k=2's compute (left gray line) over the hull and "
                 f"over the init, 95% bootstrap CI. Diamond: argmax at lambda_train.",
                 x=0.01, ha="left", color=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    f_grid = os.path.join(out_dir, f"lambda_sweep_{tag}_per_ckpt.png")
    fig.savefig(f_grid, facecolor=SURFACE); plt.close(fig)

    # 3) gain at the budgets vs training step
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=160, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, name in zip(axes, budgets):
        style(ax)
        ax.axhline(0, color=MUTED, lw=1)
        for ref, color, off in (("hull", BLUES[5], -0.6), ("init", ORANGE, 0.6)):
            ss = [s for s in steps if f"gain_vs_{ref}@{name}" in stats[s] and not (ref == "init" and s == 0)]
            v = np.array([[stats[s][f"gain_vs_{ref}@{name}"]["gain"], *stats[s][f"gain_vs_{ref}@{name}"]["ci95"]]
                          for s in ss]) * 100
            if len(ss):
                x = np.array(ss) + off
                ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=color, lw=1.6, ms=5,
                            marker="o", capsize=2, label=f"vs {'fixed-depth hull' if ref == 'hull' else 'random init'}")
        ax.set_title(f"at {name} ({budgets[name]:,.0f} forward passes / answer)", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("training step", color=MUTED)
    axes[0].set_ylabel("accuracy gain (points), 95% CI", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle(f"Accuracy gain of the re-priced policy at equal compute ({label})", x=0.01, ha="left", color=INK,
                 fontsize=11)
    fig.tight_layout()
    f_gain = os.path.join(out_dir, f"lambda_sweep_{tag}_gain.png")
    fig.savefig(f_gain, facecolor=SURFACE); plt.close(fig)

    summary = {"run": run_dir, "label": label, "lam_train": lam_train, "tau": tau, "fixed_fwd": fx.tolist(),
               "fixed_acc": fy.tolist(),
               "upper_bound_loo": None if bound is None else [{"fwd": float(x), "acc": float(y)} for x, y in bound],
               "steps": {}}
    for s in steps:
        c = curves[s]
        summary["steps"][s] = {"gains": stats[s], "curve": [{"fwd": float(x), "acc": float(y), "beta": float(b),
                                                      "lam": (lam_train + tau * b) if tau else None}
                                                     for x, y, b in c]}
    with open(os.path.join(out_dir, f"lambda_sweep_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{label}: wrote {f_all}, {f_grid}, {f_gain}")
    for s in steps:
        print(f"  step {s}: " + "; ".join(f"{k} {100 * v['gain']:+.1f} [{100 * v['ci95'][0]:+.1f}, "
                                           f"{100 * v['ci95'][1]:+.1f}]" for k, v in stats[s].items()))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--no_compute", action="store_true")
    ap.add_argument("--no_init", action="store_true", help="skip the random-init control")
    ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--sweeps", nargs="+", default=[SWEEP],
                    help="base-model sweep dirs whose answers are pooled into P and F (default: seed 0, 4 per depth); "
                         "add <SWEEP>-seed1 for 16 per depth")
    args = ap.parse_args()
    problems, P, F, pids = load_eval(args.sweeps)
    n_ans = sum(1 for d in args.sweeps for f in glob.glob(f"{d}/k1/samples.shard*.jsonl") for _ in open(f)) // len(P)
    print(f"{len(P)} problems, {n_ans} answers per problem and depth")
    bound = upper_bound_curve(*load_answers(args.sweeps, pids))
    for run in args.runs:
        if not args.no_compute:
            compute_probs(run, problems, init=not args.no_init)
        plot_run(run, P, F, args.out_dir, args.n_boot, n_ans, bound)


if __name__ == "__main__":
    main()
