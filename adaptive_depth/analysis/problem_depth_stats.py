#!/usr/bin/env python3
"""Per-problem depth statistics on DAPO-512 from the base-model fixed-depth sweeps (no generation).

Answers at each depth k = 1..4 (temperature 1.0, top_p 0.7, 16,384-token cap) are pooled from the sweeps given:
seed 0 (4 per problem and depth) and seed 1 (12 more), i.e. n = 16 per depth. One row per problem:

  min_depth_solved        smallest k with at least one correct answer (of n) within the token cap; empty if none
  min_depth_majority      smallest k with at least half of its n answers correct; empty if none
  mean_tokens_k{k}        mean answer length at depth k (all n answers, truncated ones count as 16,384)
  mean_tokens_correct_k{k} mean length of the correct answers at depth k; empty if none
  min_tokens_solved_kmax  shortest correct answer at the maximum depth (k = 4); empty if none at k = 4
  min_tokens_solved_any   shortest correct answer at any depth, and min_tokens_solved_any_k its depth
  pass{n}_k{k}            1 if any of the n answers at depth k is correct (difficulty; pass{n}_k4 at full depth)
  solve_rate_k{k}         correct / n at depth k (continuous difficulty)
  n_correct_k{k}, trunc_rate_k{k}, min_tokens_correct_k{k}   per-depth details

    python adaptive_depth/analysis/problem_depth_stats.py --out <csv> [--sweeps <dir> ...] [--n 16]
"""
import argparse
import collections
import csv
import glob
import json
import os

ROOT = "/path/to/runs/eval/depth-sweep"
SWEEP = f"{ROOT}/ouro1.4b-thinking-base-dapo17k-eval512"
SWEEPS = [SWEEP, f"{ROOT}/ouro1.4b-thinking-base-dapo17k-eval512-seed1"]
PROBLEMS = "/path/to/data/math_train/dapo17k_eval512.jsonl"
DEPTHS = [1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="+", default=SWEEPS)
    ap.add_argument("--n", type=int, default=16, help="answers per problem and depth (all sweeps together)")
    ap.add_argument("--out", default=os.path.join(SWEEP, "analysis", "per_problem_depth_stats_n16.csv"))
    args = ap.parse_args()
    n_ans = args.n
    ans = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in [f for d in args.sweeps for f in glob.glob(f"{d}/k*/samples.shard*.jsonl")]:
        for line in open(f):
            r = json.loads(line)
            ans[r["pid"]][r["k"]].append((bool(r["correct"]), int(r["n_tokens"]), bool(r["truncated"])))
    problems = [json.loads(l) for l in open(PROBLEMS)]
    rows = []
    for p in problems:
        pid = p["unique_id"]
        a = ans.get(pid, {})
        if any(len(a.get(k, [])) != n_ans for k in DEPTHS):
            raise ValueError(f"{pid}: expected {n_ans} answers at each depth, got { {k: len(a.get(k, [])) for k in DEPTHS} }")
        row = {"pid": pid, "gold": p.get("answer", "")}
        for k in DEPTHS:
            c = [t for ok, t, _ in a[k] if ok]
            row[f"n_correct_k{k}"] = len(c)
            row[f"solve_rate_k{k}"] = len(c) / n_ans
            row[f"pass{n_ans}_k{k}"] = int(len(c) > 0)
            row[f"mean_tokens_k{k}"] = sum(t for _, t, _ in a[k]) / n_ans
            row[f"mean_tokens_correct_k{k}"] = sum(c) / len(c) if c else ""
            row[f"min_tokens_correct_k{k}"] = min(c) if c else ""
            row[f"trunc_rate_k{k}"] = sum(tr for _, _, tr in a[k]) / n_ans
        row["min_depth_solved"] = next((k for k in DEPTHS if row[f"n_correct_k{k}"] >= 1), "")
        row["min_depth_majority"] = next((k for k in DEPTHS if 2 * row[f"n_correct_k{k}"] >= n_ans), "")
        row["min_tokens_solved_kmax"] = row[f"min_tokens_correct_k{DEPTHS[-1]}"]
        best = min(((t, k) for k in DEPTHS for ok, t, _ in a[k] if ok), default=None)
        row["min_tokens_solved_any"], row["min_tokens_solved_any_k"] = best if best else ("", "")
        row["problem"] = p["problem"]
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    md = collections.Counter(r["min_depth_solved"] for r in rows)
    print(f"wrote {args.out} ({n} problems)")
    print("min depth solved: " + ", ".join(f"k={k} {md[k]}" for k in DEPTHS) + f", never {md['']}")
    mm = collections.Counter(r["min_depth_majority"] for r in rows)
    print("min depth majority: " + ", ".join(f"k={k} {mm[k]}" for k in DEPTHS) + f", never {mm['']}")
    for k in DEPTHS:
        print(f"k={k}: mean tokens {sum(r[f'mean_tokens_k{k}'] for r in rows) / n:,.0f}, "
              f"solve rate {sum(r[f'solve_rate_k{k}'] for r in rows) / n:.3f}, "
              f"pass@{n_ans} {sum(r[f'pass{n_ans}_k{k}'] for r in rows) / n:.3f}, "
              f"truncated {sum(r[f'trunc_rate_k{k}'] for r in rows) / n:.3f}")
    s = sorted(r["min_tokens_solved_kmax"] for r in rows if r["min_tokens_solved_kmax"] != "")
    print(f"min tokens to solve at k=4: {len(s)} problems solved, median {s[len(s) // 2]:,}, "
          f"p10 {s[len(s) // 10]:,}, p90 {s[9 * len(s) // 10]:,}")


if __name__ == "__main__":
    main()
