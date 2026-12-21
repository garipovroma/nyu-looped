#!/usr/bin/env python3
"""Split DAPO-480 into 400 train / 80 held-out problems (seeded), plus the 32-problem overfit subset of train.

DAPO-480 = dapo17k_eval512 minus the 32 problems whose text is also in dapo17k_train (same rule as
exit_gate_sweep.py). Writes adaptive_depth/distill/splits/dapo480_split.json:
    {"seed", "train": [pid]*400, "heldout": [pid]*80, "overfit32": [pid]*32 (first 32 of train)}

    python adaptive_depth/distill/make_split.py

--extra instead writes adaptive_depth/distill/splits/dapo17k_extra_split.json: 1,600 extra training problems from
dapo17k_train (seeded; duplicate texts and any DAPO-480 text dropped), nested for data-scaling runs:
    {"seed", "extra_a": [pid]*400, "extra_b": [pid]*400, "extra_c": [pid]*800}
2x = train + extra_a, 3x = + extra_b, 5x = + extra_c (generate with gen_teacher.py --dataset dapo17k_train).

    python adaptive_depth/distill/make_split.py --extra
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
from common import DATASETS, load_problems  # noqa: E402

SEED = 0


def dapo480_rows():
    rows = load_problems("dapo17k_eval512")
    norm = lambda t: " ".join(t.split())  # noqa: E731
    seen = {norm(json.loads(l)["problem"]) for l in open(DATASETS["dapo17k_train"])}
    return [r for r in rows if norm(r["problem"]) not in seen]


def extra():
    norm = lambda t: " ".join(t.split())  # noqa: E731
    held = {norm(r["problem"]) for r in load_problems("dapo17k_eval512")}
    seen, pids = set(), []
    for r in load_problems("dapo17k_train"):
        t = norm(r["problem"])
        if t in held or t in seen:
            continue
        seen.add(t)
        pids.append(r["unique_id"])
    assert len(set(pids)) == len(pids)
    order = sorted(pids)
    random.Random(SEED).shuffle(order)
    split = {"seed": SEED, "extra_a": order[:400], "extra_b": order[400:800], "extra_c": order[800:1600]}
    out = os.path.join(HERE, "splits", "dapo17k_extra_split.json")
    json.dump(split, open(out, "w"), indent=1)
    print(f"wrote {out}: {len(pids)} candidate problems; extra_a/b/c = 400/400/800")


def main():
    if "--extra" in sys.argv:
        return extra()
    pids = [r["unique_id"] for r in dapo480_rows()]
    assert len(pids) == 480 and len(set(pids)) == 480, len(pids)
    order = pids[:]
    random.Random(SEED).shuffle(order)
    split = {"seed": SEED, "train": order[:400], "heldout": order[400:], "overfit32": order[:32]}
    out = os.path.join(HERE, "splits", "dapo480_split.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(split, open(out, "w"), indent=1)
    print(f"wrote {out}: train {len(split['train'])}, heldout {len(split['heldout'])}, overfit32 {len(split['overfit32'])}")


if __name__ == "__main__":
    main()
