#!/usr/bin/env python3
"""Merge a verl FSDP checkpoint (global_step_N/actor) into a Hugging Face model folder.

Runs verl's model merger, then copies the non-weight files from the checkpoint's
huggingface/ folder (config, tokenizer, Ouro model code) so the result loads like the base
model. The depth (total_ut_steps) stays whatever the training used.

    python adaptive_depth/eval/merge_checkpoint.py --run_dir <train run> --step 24
"""

import argparse
import json
import os
import shutil
import subprocess
import sys


def merged_dir(run_dir: str, step: int) -> str:
    return os.path.join(run_dir, "depth_eval", "merged", f"step_{step}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--step", type=int, required=True)
    args = p.parse_args()

    actor = os.path.join(args.run_dir, f"global_step_{args.step}", "actor")
    hf_src = os.path.join(actor, "huggingface")
    dst = merged_dir(args.run_dir, args.step)
    done = os.path.join(dst, ".merged")
    if os.path.exists(done):
        print(f"Already merged: {dst}")
        return
    if not os.path.isdir(actor):
        sys.exit(f"Checkpoint not found: {actor}")

    os.makedirs(dst, exist_ok=True)
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                    "--trust-remote-code", "--local_dir", actor, "--target_dir", dst], check=True)
    for name in os.listdir(hf_src):
        if not name.endswith((".safetensors", ".bin")):
            shutil.copy2(os.path.join(hf_src, name), os.path.join(dst, name))

    with open(os.path.join(dst, "config.json")) as f:
        config = json.load(f)
    assert config.get("architectures") == ["OuroForCausalLM"], config.get("architectures")
    print(f"Merged step {args.step} -> {dst} (total_ut_steps={config.get('total_ut_steps')})")
    open(done, "w").close()


if __name__ == "__main__":
    main()
