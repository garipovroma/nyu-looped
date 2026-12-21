#!/usr/bin/env python3
"""GPU checks for per-sample recurrent depth (ouro_depth.py + modeling_ouro.py `ut_depth`).

  1. vLLM: one engine at K=4 with the depth patch, one mixed batch (every prompt at k = 2, 3, 4),
     greedy. Must match fixed-depth engines (plain config total_ut_steps=k) token for token,
     up to late divergence from bf16 kernel differences between batch shapes.
  2. HF: logits with per-token `ut_depth` must equal exit_at_step=k-1 for each row (padded batch)
     and in verl's packed layout (1, total_nnz).

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python adaptive_depth/common/test_ouro_depth.py --out_dir <dir>
"""

import argparse
import gc
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # engine in this process, so the patch applies
os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "adaptive_depth", "eval"))

import torch  # noqa: E402

from adaptive_depth.common import ouro_depth  # noqa: E402
from common import build_prompt, load_problems, make_depth_model_dir  # noqa: E402

DEPTHS = [2, 3, 4]


def agree_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def vllm_generate(model_path, tokenizer_path, prompts, max_tokens, depths, out_json):
    """One engine in a fresh process (an in-process engine does not give its GPU memory back).
    depths=None: plain generate; otherwise one depth per prompt via the patch."""
    from vllm import LLM, SamplingParams

    greedy = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    ouro_depth.patch_vllm()
    llm = LLM(model=model_path, tokenizer=tokenizer_path, trust_remote_code=True, dtype="bfloat16",
              gpu_memory_utilization=0.3, max_model_len=4096, seed=0)
    params = greedy if depths is None else ouro_depth.sampling_params_with_depths(greedy, depths)
    outs = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, params)]
    with open(out_json, "w") as f:
        json.dump(outs, f)


def run_engine(model_path, tokenizer_path, prompts, max_tokens, depths, out_dir, name):
    import subprocess
    spec = os.path.join(out_dir, f"{name}.spec.json")
    out = os.path.join(out_dir, f"{name}.tokens.json")
    with open(spec, "w") as f:
        json.dump({"model_path": model_path, "tokenizer_path": tokenizer_path, "prompts": prompts,
                   "max_tokens": max_tokens, "depths": depths, "out_json": out}, f)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--engine_spec", spec], check=True)
    with open(out) as f:
        return json.load(f)


def test_vllm(model_path, prompts, max_tokens, out_dir):
    requests = [(p, d) for p in range(len(prompts)) for d in DEPTHS]
    # Patched engine at K=4: one mixed batch, then the same prompts with no depth (= all loops).
    mixed_list = run_engine(model_path, model_path, [prompts[p] for p, _ in requests], max_tokens,
                            [d for _, d in requests], out_dir, "mixed")
    mixed = dict(zip(requests, mixed_list))
    default = run_engine(model_path, model_path, prompts, max_tokens, None, out_dir, "default")
    fixed = {}
    for d in DEPTHS:
        for p, toks in enumerate(run_engine(make_depth_model_dir(model_path, d, out_dir), model_path, prompts,
                                            max_tokens, None, out_dir, f"fixed_k{d}")):
            fixed[(p, d)] = toks

    rows = []
    for (p, d), toks in mixed.items():
        rows.append({"prompt": p, "k": d, "agree": agree_prefix(toks, fixed[(p, d)]),
                     "len": min(len(toks), len(fixed[(p, d)]))})
    for p, toks in enumerate(default):
        rows.append({"prompt": p, "k": "default", "agree": agree_prefix(toks, fixed[(p, 4)]),
                     "len": min(len(toks), len(fixed[(p, 4)]))})
    for r in rows:
        print(f"vLLM  prompt {r['prompt']} k={r['k']}: {r['agree']}/{r['len']} leading tokens agree")
    # Different depths must actually give different text (the patch is not a no-op).
    distinct = sum(mixed[(p, 2)] != mixed[(p, 4)] for p in range(len(prompts)))
    print(f"vLLM  k=2 vs k=4 outputs differ for {distinct}/{len(prompts)} prompts")
    ok = distinct > 0 and sum(r["agree"] >= min(32, r["len"]) for r in rows) >= 0.75 * len(rows)
    return ok, rows


def test_hf(model_path, prompts, tokenizer):
    from transformers import AutoModelForCausalLM

    # flash_attention_2 like verl's actor: with padding removed, sequences are packed into one row and
    # kept apart by position_ids, which only the flash-attn varlen path honours.
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                 attn_implementation="flash_attention_2",
                                                 local_files_only=True).cuda().eval()
    tokenizer.padding_side = "right"
    enc = tokenizer(prompts[: len(DEPTHS)], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    depths = torch.tensor(DEPTHS[: enc.input_ids.shape[0]], device="cuda")
    with torch.no_grad():
        mixed = model(**enc, ut_depth=depths.view(-1, 1)).logits.float()
        max_err = 0.0
        for i, d in enumerate(depths.tolist()):
            ref = model(**enc, exit_at_step=d - 1).logits.float()[i]
            mask = enc.attention_mask[i].bool()
            max_err = max(max_err, (mixed[i][mask] - ref[mask]).abs().max().item())
        # Packed layout (verl use_remove_padding): one row, per-token depths via the module override.
        mask = enc.attention_mask.bool()
        packed_ids = enc.input_ids[mask].unsqueeze(0)
        packed_pos = torch.cat([torch.arange(int(m.sum()), device="cuda") for m in enc.attention_mask]).unsqueeze(0)
        packed_depth = depths.view(-1, 1).expand_as(enc.input_ids)[mask].unsqueeze(0)
        mods = [m for n, m in sys.modules.items() if n.endswith("modeling_ouro") and hasattr(m, "set_ut_depth_override")]
        for m in mods:
            m.set_ut_depth_override(packed_depth)
        try:
            packed = model(input_ids=packed_ids, position_ids=packed_pos).logits.float()[0]
        finally:
            for m in mods:
                m.set_ut_depth_override(None)
        # Baseline: the same packed-vs-per-sequence comparison without ut_depth (all loops). The two
        # are different attention kernel calls (varlen vs single sequence), so they differ by bf16
        # noise; a wrong depth mapping would be far larger (k=2 vs k=4 logits differ by ~10+).
        packed_plain = model(input_ids=packed_ids, position_ids=packed_pos).logits.float()[0]
        packed_err = baseline_err = 0.0
        offset = 0
        for i, d in enumerate(depths.tolist()):
            n = int(enc.attention_mask[i].sum())
            seq = enc.input_ids[i : i + 1, :n]
            ref = model(input_ids=seq, exit_at_step=d - 1).logits.float()[0]
            ref_plain = model(input_ids=seq, exit_at_step=model.config.total_ut_steps - 1).logits.float()[0]
            packed_err = max(packed_err, (packed[offset : offset + n] - ref).abs().max().item())
            baseline_err = max(baseline_err, (packed_plain[offset : offset + n] - ref_plain).abs().max().item())
            offset += n
    print(f"HF    padded batch: max |logit diff| vs exit_at_step = {max_err:.2e}")
    print(f"HF    packed layout: max |logit diff| vs per-sequence exit_at_step = {packed_err:.2e} "
          f"(kernel-noise baseline without ut_depth: {baseline_err:.2e})")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    packed_ok = packed_err <= 2 * baseline_err + 0.1
    return max_err < 1e-3 and packed_ok, {"padded_max_err": max_err, "packed_max_err": packed_err,
                                          "packed_baseline_err": baseline_err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=os.path.join(REPO_ROOT, "models", "Ouro-1.4B-Thinking"))
    ap.add_argument("--n_prompts", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--skip_vllm", action="store_true")
    ap.add_argument("--engine_spec", default=None, help=argparse.SUPPRESS)  # internal: one vLLM engine
    args = ap.parse_args()
    if args.engine_spec:
        with open(args.engine_spec) as f:
            vllm_generate(**json.load(f))
        return
    if not args.out_dir:
        ap.error("--out_dir is required")
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    prompts = [build_prompt(r["problem"], tokenizer) for r in load_problems("math500", args.n_prompts)]

    hf_ok, hf_res = test_hf(args.model_path, prompts, tokenizer)
    vllm_ok, vllm_rows = (True, []) if args.skip_vllm else test_vllm(args.model_path, prompts, args.max_tokens,
                                                                      args.out_dir)
    with open(os.path.join(args.out_dir, "test_ouro_depth.json"), "w") as f:
        json.dump({"hf": hf_res, "vllm": vllm_rows, "hf_ok": hf_ok, "vllm_ok": vllm_ok}, f, indent=2)
    print(f"RESULT hf={'PASS' if hf_ok else 'FAIL'} vllm={'PASS' if vllm_ok else 'FAIL'}")
    sys.exit(0 if hf_ok and vllm_ok else 1)


if __name__ == "__main__":
    main()
