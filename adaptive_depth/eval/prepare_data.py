#!/usr/bin/env python3
"""Convert AIME 2024/2025 and OlympiadBench to the JSONL format depth_sweep.py reads.

Each row: {unique_id, problem, answer, level, subject}. Run on a node with internet access
(the login node); compute nodes read the written files offline.

    HF_HOME=/path/to/hf_cache python adaptive_depth/eval/prepare_data.py
    # DAPO-Math-17k (training candidates); large, so run it in a SLURM job, not on the login node:
    HF_HOME=/path/to/hf_cache HF_HUB_OFFLINE=1 python adaptive_depth/eval/prepare_data.py dapo17k
"""

import json
import os

import pandas as pd
from huggingface_hub import hf_hub_download

OUT_DIR = "/path/to/data/math_eval"


def read(repo, filename):
    return pd.read_parquet(hf_hub_download(repo, filename, repo_type="dataset"))


def write(name, rows):
    path = os.path.join(OUT_DIR, f"{name}.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} problems -> {path}")


def aime():
    rows = []
    for repo, filename in [("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet"),
                           ("yentinglin/aime_2025", "data/train-00000-of-00001-243207c6c994e1bd.parquet")]:
        df = read(repo, filename)
        for i, r in df.reset_index(drop=True).iterrows():
            year = str(r["year"])
            rows.append({"unique_id": f"aime{year}/{i}", "problem": r["problem"],
                         "answer": str(r["answer"]).strip(), "level": None, "subject": f"AIME {year}"})
    return rows


def olympiadbench():
    """English, text-only, open-ended math subset (the one most papers report)."""
    df = read("Hothan/OlympiadBench", "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet")
    rows = []
    for _, r in df.iterrows():
        # final_answer is a list; multi-answer items store "$a$,$b$" in one string.
        answer = ", ".join(str(a) for a in r["final_answer"]).replace("$", "").strip()
        rows.append({"unique_id": f"olympiadbench/{r['id']}", "problem": r["question"], "answer": answer,
                     "level": None, "subject": r["subfield"],
                     "answer_type": r["answer_type"], "is_multiple_answer": str(r["is_multiple_answer"]) == "True",
                     "unit": None if str(r["unit"]) == "None" else str(r["unit"])})
    return rows


TRAIN_DIR = "/path/to/data/math_train"
DAPO_PRE = ("Solve the following math problem step by step. The last line of your response should be of the "
            "form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n")
DAPO_SUF = '\n\nRemember to put your answer on its own line after "Answer:".'


def dapo17k():
    """DAPO-Math-17k: the parquet repeats each of ~17k problems many times (1.79M rows), so stream
    it in batches and keep the first row per problem id. DAPO's own answer-format wrapper is
    stripped so the problem can be used with our \\boxed{} prompt."""
    import pyarrow.parquet as pq
    path = hf_hub_download("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet", repo_type="dataset")
    rows, seen, unwrapped = [], set(), 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=["prompt", "reward_model", "extra_info"]):
        for r in batch.to_pylist():
            idx = r["extra_info"]["index"]
            if idx in seen:
                continue
            seen.add(idx)
            text = r["prompt"][0]["content"]
            if text.startswith(DAPO_PRE) and text.endswith(DAPO_SUF):
                text = text[len(DAPO_PRE):-len(DAPO_SUF)]
                unwrapped += 1
            rows.append({"unique_id": f"dapo/{idx}", "problem": text.strip(),
                         "answer": str(r["reward_model"]["ground_truth"]).strip(),
                         "level": None, "subject": "DAPO-Math-17k"})
    print(f"dapo17k: {len(rows)} unique problems ({unwrapped} with the DAPO wrapper stripped)")
    return rows


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["dapo17k"]:
        os.makedirs(TRAIN_DIR, exist_ok=True)
        rows = dapo17k()
        with open(os.path.join(TRAIN_DIR, "dapo17k.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        sys.exit(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    write("aime24_25", aime())
    write("olympiadbench", olympiadbench())
