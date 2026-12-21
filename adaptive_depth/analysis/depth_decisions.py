#!/usr/bin/env python3
"""How the depth policy's decisions evolve during training, split by per-problem difficulty (no GPU, no generation).

Decisions: pi(k|x) of every checkpoint on DAPO-512 (cached by adaptive_depth/eval/policy_lambda_sweep.py in
<run>/depth_policy/lambda_sweep/probs_step_N.npy; step 0 = random init), read as the share of samples that go to
depth k. Outcome: a sample at depth k on problem x is solved with probability solve_rate_k(x), from the 16-answer
per-problem stats (reports/data/dapo512_per_problem_depth_stats_n16.csv). Every number is an expectation over the
policy's samples, averaged over the problems of a group.

Figures (training step on x, one row per run, one column per group), in --out_dir:
  depth_share_by_difficulty.png     share of samples at k = 1..4
  outcome_by_difficulty.png         solved / failed at each depth (8 bands; solid = solved, hatched = failed)
  failure_by_difficulty.png         solved / avoidable failure (a better depth for this problem solves more) /
                                    unavoidable failure (fails at the best depth too)
  depth_share_by_min_depth.png      share of samples at each depth, grouped by the smallest depth with a correct answer
  depth_share_by_min_tokens.png     same, grouped by the shortest correct answer at k = 4
  preference_vs_difficulty.png      Spearman correlation of log pi(k|x)/pi(3|x) with difficulty, k = 1, 2, 4
  depth_share_lines_<run>.png       share of samples at k = 1..4 as lines, one panel per difficulty bin
  depth_vs_difficulty.png           Spearman correlation of the most probable (and expected) depth with difficulty
and depth_decisions.json with every plotted number.

    python adaptive_depth/analysis/depth_decisions.py --runs <run dir> [...] --out_dir reports/figures/depth_decisions
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "adaptive_depth", "eval"))
from replay_depth_policy import DEPTHS, load_eval  # noqa: E402

STATS = os.path.join(REPO, "reports", "data", "dapo512_per_problem_depth_stats_n16.csv")
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
DEPTH_COLORS = ["#a9cbf3", "#5598e7", "#1c5cab", "#0d2f5c"]  # k = 1..4, light to dark
FAILED_COLORS = ["#eaf2fc", "#d0e2f8", "#b3c7e0", "#9aa6b6"]  # pale tints of the same, for failed samples
SOLVED, AVOID, UNAVOID = "#2a78d6", "#eb6834", "#b9b7ae"
# difficulty = correct answers out of 16 at k = 4; (label, lo, hi) inclusive
DIFF_BINS = [("easy", 12, 16), ("medium", 6, 11), ("hard", 1, 5), ("unsolved", 0, 0)]


def run_info(run_dir):
    lam = re.findall(r"-lam([\d.]+)-", os.path.basename(run_dir))
    return f"lambda_train {float(lam[0]):g}" if lam else os.path.basename(run_dir)


def groups(rows):
    """{figure key: [(column label, boolean mask over problems)]}"""
    n4 = np.array([int(r["n_correct_k4"]) for r in rows])
    diff = [(f"{name} ({lo}-{hi}/16 at k=4)" if hi > lo else f"{name} ({lo}/16 at k=4)", (n4 >= lo) & (n4 <= hi))
            for name, lo, hi in DIFF_BINS]
    md = np.array([int(r["min_depth_solved"]) if r["min_depth_solved"] else 0 for r in rows])
    mind = [(f"needs k={k}", md == k) for k in DEPTHS] + [("never solved", md == 0)]
    mt = np.array([int(r["min_tokens_solved_kmax"]) if r["min_tokens_solved_kmax"] else -1 for r in rows])
    solved = mt >= 0
    t1, t2 = np.percentile(mt[solved], [100 / 3, 200 / 3])
    mtok = [(f"short (< {t1 / 1000:.1f}k tokens)", solved & (mt < t1)),
            (f"mid ({t1 / 1000:.1f}k-{t2 / 1000:.1f}k)", solved & (mt >= t1) & (mt < t2)),
            (f"long (>= {t2 / 1000:.1f}k)", solved & (mt >= t2)), ("unsolved at k=4", ~solved)]
    return {"difficulty": diff, "min_depth": mind, "min_tokens": mtok}


def stats(q, S, mask):
    """Expected shares over the policy's samples on the problems in mask."""
    q, S = q[mask], S[mask]
    best = S.max(1, keepdims=True)
    return {"share": q.mean(0), "solved": (q * S).mean(0), "failed": (q * (1 - S)).mean(0),
            "avoidable": (q * (best - S)).sum(1).mean(), "unavoidable": (1 - best).mean()}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def figure(runs, cols, title, draw, legend, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    nr, nc = len(runs), len(cols)
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.7 * nr + 1.2), squeeze=False, sharey=True,
                             layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    for i, run in enumerate(runs):
        for j, (label, mask) in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            draw(ax, run, mask)
            ax.set_xlim(0, run["steps"][-1])
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_title(f"{label}, n={mask.sum()}" if i == 0 else f"n={mask.sum()}", fontsize=9, color=INK,
                         loc="left")
            if j == 0:
                ax.set_ylabel(f"{run['label']}\nshare of samples", fontsize=9, color=MUTED)
            if i == nr - 1:
                ax.set_xlabel("training step", fontsize=9, color=MUTED)
    handles, labels = legend
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4), frameon=False, fontsize=8)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


PAIR_COLORS = {1: "#eb6834", 2: "#5598e7", 4: "#0d2f5c"}  # the depth compared with k = 3


def preference_vs_difficulty(runs, difficulty, path, n_boot=200):
    """Spearman correlation over problems between log pi(k|x)/pi(3|x) and difficulty, per checkpoint, 95% bootstrap CI."""
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(difficulty), len(difficulty)) for _ in range(n_boot)]

    def spearman(a, b):
        return np.corrcoef(rankdata(a), rankdata(b))[0, 1]

    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.9), squeeze=False, sharey=True,
                             layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    for ax, run in zip(axes[0], runs):
        style(ax)
        ax.axhline(0, color=MUTED, lw=0.8)
        ends = {}
        for k, c in PAIR_COLORS.items():
            corr, lo, hi = [], [], []
            for s in run["steps"]:
                lr = np.log(run["q"][s][:, DEPTHS.index(k)]) - np.log(run["q"][s][:, DEPTHS.index(3)])
                bs = [spearman(lr[b], difficulty[b]) for b in boots]
                corr.append(spearman(lr, difficulty))
                lo.append(np.percentile(bs, 2.5))
                hi.append(np.percentile(bs, 97.5))
            ax.fill_between(run["steps"], lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(run["steps"], corr, color=c, lw=2, marker="o", ms=3)
            ends[k] = corr[-1]
        # direct labels at the line ends, pushed apart so they do not overlap
        ys = {}
        for k in sorted(ends, key=ends.get):
            ys[k] = max(ends[k], max(ys.values(), default=-9) + 0.07)
        for k, y in ys.items():
            ax.annotate(f"k={k} vs k=3", (run["steps"][-1], ends[k]), xytext=(run["steps"][-1] * 1.02, y),
                        textcoords="data", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, run["steps"][-1] * 1.25)
        ax.set_xticks([t for t in ax.get_xticks() if t <= run["steps"][-1]])
        ax.set_ylim(-0.7, 0.7)
        ax.set_title(run["label"], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("training step (0 = random init)", fontsize=9, color=MUTED)
    axes[0, 0].set_ylabel("Spearman corr. of log pi(k|x) / pi(3|x)\nwith difficulty, 95% CI", fontsize=9, color=MUTED)
    fig.suptitle("Does the policy prefer depth k over k=3 more on harder problems?\n"
                 "difficulty = 1 - solve rate at k=4 (16 answers); > 0: k chosen relatively more often as problems get "
                 "harder", x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


LINE_COLORS = ["#eb6834", "#86b6ef", "#2a78d6", "#0d2f5c"]  # k = 1..4
RUN_COLORS = ["#1c5cab", "#eb6834"]


def end_labels(ax, x, ends, gap):
    """Direct labels at the line ends, pushed apart so they do not overlap. ends: [(y, text)]"""
    prev = -9
    for y, text in sorted(ends):
        yl = max(y, prev + gap)
        ax.annotate(text, (x, y), xytext=(x, yl), textcoords="data", va="center", fontsize=8, color=INK)
        prev = yl


def depth_share_lines(run, cols, S, path):
    """Share of samples at each depth during training, one panel per difficulty bin."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=160, sharex=True, sharey=True, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    steps = run["steps"]
    for ax, (label, mask) in zip(axes.flat, cols):
        style(ax)
        share = np.array([stats(run["q"][s], S, mask)["share"] for s in steps])
        for j, k in enumerate(DEPTHS):
            ax.plot(steps, share[:, j], color=LINE_COLORS[j], lw=2, marker="o", ms=2.5, label=f"k={k}")
        end_labels(ax, steps[-1] * 1.02, [(share[-1, j], f"k={k}") for j, k in enumerate(DEPTHS)], 0.045)
        ax.set_xlim(0, steps[-1] * 1.12)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(f"{label}, n={mask.sum()}", loc="left", color=INK, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("training step (0 = random init)", color=MUTED)
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= steps[-1]])
    for ax in axes[:, 0]:
        ax.set_ylabel("share of the policy's samples", color=MUTED)
    fig.suptitle(f"Where the policy's samples go during training, by difficulty ({run['label']})", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def depth_vs_difficulty(runs, difficulty, path, n_boot=200):
    """Spearman correlation over problems between the policy's depth and difficulty, per checkpoint, 95% bootstrap CI.
    Solid: most probable depth argmax_k pi(k|x) (undefined while it is the same for every problem); dashed: expected
    depth sum_k k pi(k|x)."""
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(difficulty), len(difficulty)) for _ in range(n_boot)]

    def spearman(a, b):
        return np.corrcoef(rankdata(a), rankdata(b))[0, 1] if np.ptp(a) > 0 else np.nan

    fig, ax = plt.subplots(figsize=(9, 6), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.axhline(0, color=MUTED, lw=1)
    out = {}
    with np.errstate(invalid="ignore"):
        for run, c in zip(runs, RUN_COLORS):
            out[run["label"]] = {}
            for name, f, ls in (("most probable depth", lambda q: np.array(DEPTHS)[q.argmax(1)], "-"),
                                ("expected depth", lambda q: q @ np.array(DEPTHS, float), (0, (4, 3)))):
                corr, lo, hi = [], [], []
                for s in run["steps"]:
                    d = f(run["q"][s])
                    bs = [spearman(d[b], difficulty[b]) for b in boots]
                    corr.append(spearman(d, difficulty))
                    lo.append(np.nanpercentile(bs, 2.5) if not np.all(np.isnan(bs)) else np.nan)
                    hi.append(np.nanpercentile(bs, 97.5) if not np.all(np.isnan(bs)) else np.nan)
                if ls == "-":
                    ax.fill_between(run["steps"], lo, hi, color=c, alpha=0.15, lw=0)
                ax.plot(run["steps"], corr, color=c, lw=2 if ls == "-" else 1.4, ls=ls, marker="o" if ls == "-" else None,
                        ms=3, label=f"{run['label']}, {name}")
                out[run["label"]][name] = {"steps": run["steps"], "corr": corr, "ci95": [lo, hi]}
    ax.set_xlabel("training step (0 = random init)", color=MUTED)
    ax.set_ylabel("Spearman correlation with difficulty (95% CI)", color=MUTED)
    ax.set_ylim(-0.8, 0.3)
    ax.set_title("Does the policy give harder problems fewer loops? Correlation of its depth with difficulty",
                 loc="left", color=INK, fontsize=11)
    ax.text(0.01, 0.02, "difficulty = 1 - solve rate at k=4 (16 answers); < 0: fewer loops on harder problems.\n"
            "Most probable depth: no value while it is k=3 for every problem.", transform=ax.transAxes, fontsize=8,
            color=MUTED, va="bottom")
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.patches import Patch

    _, _, _, pids = load_eval()  # the row order of the cached probabilities
    by_pid = {r["pid"]: r for r in csv.DictReader(open(STATS))}
    rows = [by_pid[p] for p in pids]
    S = np.array([[float(r[f"solve_rate_k{k}"]) for k in DEPTHS] for r in rows])
    G = groups(rows)

    runs = []
    for rd in args.runs:
        cache = os.path.join(rd, "depth_policy", "lambda_sweep")
        steps = sorted(int(re.findall(r"probs_step_(\d+)", f)[0]) for f in glob.glob(f"{cache}/probs_step_*.npy"))
        runs.append({"dir": rd, "label": run_info(rd), "steps": steps,
                     "q": {s: np.load(f"{cache}/probs_step_{s}.npy") for s in steps}})
    os.makedirs(args.out_dir, exist_ok=True)

    def series(run, mask, key):
        return np.array([stats(run["q"][s], S, mask)[key] for s in run["steps"]])

    depth_legend = ([Patch(color=c) for c in DEPTH_COLORS], [f"k={k}" for k in DEPTHS])

    def draw_share(ax, run, mask):
        ax.stackplot(run["steps"], series(run, mask, "share").T, colors=DEPTH_COLORS, edgecolor=SURFACE, lw=0.6)

    def draw_outcome(ax, run, mask):
        solved, failed = series(run, mask, "solved"), series(run, mask, "failed")
        polys = ax.stackplot(run["steps"], np.vstack([solved.T, failed.T]), colors=DEPTH_COLORS + FAILED_COLORS,
                             edgecolor=SURFACE, lw=0.6)
        for p, c in zip(polys[len(DEPTHS):], DEPTH_COLORS):
            p.set_hatch("////")
            p.set_edgecolor(c)
        ax.plot(run["steps"], solved.sum(1), color=INK, lw=1.2)

    def draw_failure(ax, run, mask):
        sv = series(run, mask, "solved").sum(1)
        ax.stackplot(run["steps"], [sv, series(run, mask, "avoidable"), series(run, mask, "unavoidable")],
                     colors=[SOLVED, AVOID, UNAVOID], edgecolor=SURFACE, lw=0.6)

    outcome_legend = ([Patch(color=c) for c in DEPTH_COLORS] +
                      [Patch(facecolor=f, edgecolor=c, hatch="////") for f, c in zip(FAILED_COLORS, DEPTH_COLORS)],
                      [f"solved at k={k}" for k in DEPTHS] + [f"failed at k={k}" for k in DEPTHS])
    failure_legend = ([Patch(color=c) for c in (SOLVED, AVOID, UNAVOID)],
                      ["solved", "avoidable failure (another depth solves this problem more often)",
                       "unavoidable failure (fails at the best depth too)"])
    note = "pi(k|x) of each checkpoint on DAPO-512 (step 0 = random init); outcomes from 16 base-model answers per depth"
    figure(runs, G["difficulty"], f"Where the policy's samples go, by difficulty\n{note}", draw_share, depth_legend,
           os.path.join(args.out_dir, "depth_share_by_difficulty.png"))
    figure(runs, G["difficulty"], "Solved and failed samples at each depth, by difficulty "
           f"(black line: accuracy)\n{note}", draw_outcome, outcome_legend,
           os.path.join(args.out_dir, "outcome_by_difficulty.png"))
    figure(runs, G["difficulty"], f"Why samples fail, by difficulty\n{note}", draw_failure, failure_legend,
           os.path.join(args.out_dir, "failure_by_difficulty.png"))
    figure(runs, G["min_depth"], "Where the policy's samples go, by the smallest depth with a correct answer (of 16)"
           f"\n{note}", draw_share, depth_legend, os.path.join(args.out_dir, "depth_share_by_min_depth.png"))
    figure(runs, G["min_tokens"], "Where the policy's samples go, by the shortest correct answer at k=4 (terciles)"
           f"\n{note}", draw_share, depth_legend, os.path.join(args.out_dir, "depth_share_by_min_tokens.png"))
    preference_vs_difficulty(runs, 1 - S[:, DEPTHS.index(4)], os.path.join(args.out_dir, "preference_vs_difficulty.png"))
    for run in runs:
        parts = os.path.basename(run["dir"].rstrip("/")).split("_")
        depth_share_lines(run, G["difficulty"], S,
                          os.path.join(args.out_dir, f"depth_share_lines_{parts[1]}_{parts[-1]}.png"))
    corr = depth_vs_difficulty(runs, 1 - S[:, DEPTHS.index(4)], os.path.join(args.out_dir, "depth_vs_difficulty.png"))

    out = {"stats_csv": STATS, "runs": [], "depth_vs_difficulty": corr}
    for run in runs:
        r = {"run": run["dir"], "label": run["label"], "steps": run["steps"], "groups": {}}
        for key, cols in G.items():
            for label, mask in cols:
                r["groups"][f"{key}: {label}"] = {"n": int(mask.sum()), **{
                    k: series(run, mask, k).tolist() for k in ("share", "solved", "failed", "avoidable", "unavoidable")}}
        out["runs"].append(r)
    with open(os.path.join(args.out_dir, "depth_decisions.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_tables(out, os.path.join(args.out_dir, "depth_decisions_tables.md"))


def write_tables(out, path):
    """Depth share and outcome by difficulty as markdown tables: rows = checkpoints, columns = difficulty bins."""
    def pct(x):
        return f"{100 * x:.0f}"

    def cols(r, key):
        return [(g, v) for g, v in r["groups"].items() if g.startswith(key + ": ")]

    def head(r, key):
        names = [f"{g.split(': ', 1)[1].split(' (')[0]} ({v['n']})" for g, v in cols(r, key)]
        return ["| step | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]

    def rows_at(r):
        steps = r["steps"]
        stride = 10 * -(-len(steps) // 10)  # at most about 10 rows
        return [i for i, s in enumerate(steps) if s % stride == 0 or i == len(steps) - 1]

    L = ["# Depth-policy decisions by difficulty (tables)", "",
         "All numbers are % of the policy's samples (pi(k|x) averaged over the problems of a bin); outcomes from",
         "16 base-model answers per depth. Step 0 = the random init. Difficulty = correct answers out of 16 at",
         "k=4 (easy 12-16, medium 6-11, hard 1-5, unsolved 0).", ""]
    sections = [
        ("1. Where samples go, by difficulty: % at k=1 / k=2 / k=3 / k=4", "difficulty",
         lambda v, i: " / ".join(pct(x) for x in v["share"][i])),
        ("2. Outcome, by difficulty: % solved / avoidable failure / unavoidable failure", "difficulty",
         lambda v, i: f"{pct(sum(v['solved'][i]))} / {pct(v['avoidable'][i])} / {pct(v['unavoidable'][i])}"),
    ]
    for title, key, cell in sections:
        L += [f"## {title}", ""]
        if key == "difficulty" and title.startswith("2."):
            L += ["Avoidable: another depth solves this problem more often; unavoidable: fails at the best depth too.", ""]
        for r in out["runs"]:
            L += [f"**{r['label']}**", ""] + head(r, key)
            for i in rows_at(r):
                L.append(f"| {r['steps'][i]} | " + " | ".join(cell(v, i) for _, v in cols(r, key)) + " |")
            L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))
    print("wrote", path)


if __name__ == "__main__":
    main()
