"""Shared helpers for the depth-sweep eval: data loading, depth override, grading."""

import glob
import json
import os
import random
import sys
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from math_utils import check_math_answer, extract_boxed_answer, format_math_prompt  # noqa: E402

DATASETS = {
    "math500": "/path/to/hf_cache/hub/datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl",
    # Written by prepare_data.py.
    "aime": "/path/to/data/math_eval/aime24_25.jsonl",
    "olympiadbench": "/path/to/data/math_eval/olympiadbench.jsonl",
    # Training candidates (prepare_data.py dapo17k).
    "dapo17k": "/path/to/data/math_train/dapo17k.jsonl",
    # Held-out 512 (never trained on) and the training pool without them.
    "dapo17k_eval512": "/path/to/data/math_train/dapo17k_eval512.jsonl",
    "dapo17k_train": "/path/to/data/math_train/dapo17k_train.jsonl",
    # 2,000 more for the depth-gain probe: random from dapo17k_train, excluding train960 and eval512.
    "dapo17k_mine2000": "/path/to/data/math_train/dapo17k_mine2000.jsonl",
    # 3,000 more, disjoint from train960, eval512 and mine2000.
    "dapo17k_mine3000b": "/path/to/data/math_train/dapo17k_mine3000b.jsonl",
    # 4,096 random problems from mine2000 + mine3000b, re-swept with 12 more samples per depth
    # (sweep seed 1) for cleaner depth-gain labels (16 samples per depth with the original 4).
    "dapo17k_relabel4096": "/path/to/data/math_train/dapo17k_relabel4096.jsonl",
    # Depth table for RL without sampling: 16 answers per depth on 8,000 problems = relabel4096 (k2/k3 already
    # swept 16x; k1/k4 swept for the table) + 3,904 random others from dapo17k_train (all depths), never eval512.
    "dapo17k_table_new3904": "/path/to/data/math_train/dapo17k_table_new3904.jsonl",
    "dapo17k_table8k": "/path/to/data/math_train/dapo17k_table8k.jsonl",
}
DEFAULT_MATH500 = DATASETS["math500"]


def load_problems(path: str = DEFAULT_MATH500, limit: Optional[int] = None,
                  subset_seed: int = 0) -> List[Dict]:
    """Load problem rows (a DATASETS name or a JSONL path with problem/answer fields).
    With `limit`, take a fixed random subset (same for every k)."""
    path = DATASETS.get(path, path)
    matches = sorted(glob.glob(path))
    if not matches:
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with open(matches[-1]) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for i, row in enumerate(rows):
        row.setdefault("unique_id", f"row/{i}")
    if limit is not None and limit < len(rows):
        idx = sorted(random.Random(subset_seed).sample(range(len(rows)), limit))
        rows = [rows[i] for i in idx]
    return rows


def build_prompt(problem: str, tokenizer) -> str:
    """Zero-shot prompt, identical to the GRPO training prompt (data_utils.convert_math_to_parquet)."""
    return format_math_prompt(problem, tokenizer, use_few_shot=False)


def grade(response: str, gold: str) -> Dict:
    """Same rule as the training reward (math_utils.reward.compute_score): last \\boxed{} in the full text."""
    pred = extract_boxed_answer(response)
    correct = pred is not None and check_math_answer(pred, gold)
    return {"extracted_pred": pred, "has_boxed": pred is not None, "correct": bool(correct)}


def make_depth_model_dir(model_path: str, k: int, out_dir: str) -> str:
    """Create `out_dir/model_k{k}`: symlinks to every file of `model_path`, with config.json's
    total_ut_steps set to k. vLLM's Ouro reads total_ut_steps at engine build time (one
    attention/KV cache per loop), so each depth needs its own engine and config."""
    model_path = os.path.abspath(model_path)
    dst = os.path.join(out_dir, f"model_k{k}")
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(model_path):
        if name in ("config.json", ".cache"):
            continue
        link = os.path.join(dst, name)
        if not os.path.lexists(link):
            try:
                os.symlink(os.path.join(model_path, name), link)
            except FileExistsError:  # another shard writing to the same out_dir got there first
                pass
    with open(os.path.join(model_path, "config.json")) as f:
        config = json.load(f)
    config["total_ut_steps"] = k
    # atomic write: shards sharing out_dir rewrite this file while others are reading it
    tmp = os.path.join(dst, f".config.json.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, os.path.join(dst, "config.json"))
    return dst
