#!/usr/bin/env python3
"""Check the vLLM exit-gate patch (ouro_exit_gate.py) against an independent HF reference.

1. vLLM greedy generations for a few DAPO-512 problems at several q, with per-sample exit-depth counts.
2. HF reference, teacher-forced on prompt + vLLM generation, no KV cache, same real-exit rule: after each loop
   (hook on the final norm, which runs once per loop) the gate updates every token's exit CDF; a token that has
   exited has its k_proj/v_proj outputs at deeper loops replaced by its exit-loop ones (hooks; RoPE depends only
   on position, so pre-RoPE substitution equals post-RoPE). Every decision is causal, so this full-sequence pass
   reproduces incremental decoding. Compared: per-depth counts over generated positions, and greedy agreement of
   the reference's exit-loop logits with the vLLM tokens (bf16 noise flips a few near-threshold exits).
Run with --compiled to also exercise CUDA graphs / torch.compile (default eager).
"""
import argparse
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from common import REPO_ROOT, build_prompt, load_problems, make_depth_model_dir

sys.path.insert(0, REPO_ROOT)
from adaptive_depth.common import ouro_exit_gate  # noqa: E402


def hf_reference(hf, ids, q, mode="real"):
    """(exit_step per position, logits at each position's exit loop). mode "real": K/V frozen after exit (hooks);
    "select": Ouro's own threshold mode (all loops computed), via modeling_ouro's exit_threshold."""
    import torch
    m = hf.model
    K = m.total_ut_steps
    T = ids.shape[1]
    st = {"t": 0, "exited": torch.zeros(T, dtype=torch.bool, device=ids.device),
          "exit_step": torch.full((T,), K - 1, dtype=torch.long, device=ids.device),
          "cdf": torch.zeros(T, device=ids.device), "rem": torch.ones(T, device=ids.device), "carry": {}}

    def kv_hook(key):
        def hook(_mod, _inp, out):
            done = st["exited"].view(1, T, 1)
            if st["t"] > 0 and mode == "real":
                out = torch.where(done, st["carry"][key], out)
            st["carry"][key] = out
            return out
        return hook

    def norm_hook(_mod, _inp, out):
        t = st["t"]
        if t < K - 1:  # modeling_ouro arithmetic: bf16 lambda/pdf/remaining, cumsum -> bf16, q cast to bf16
            lam = torch.sigmoid(m.early_exit_gate(out).squeeze(-1))[0]
            rem = st.get("rem_lo")
            rem = torch.ones_like(lam) if rem is None else rem
            st["cdf"] = st["cdf"] + (lam * rem).float()
            st["rem_lo"] = rem * (1 - lam)
            hit = (st["cdf"].to(lam.dtype) >= torch.tensor(q, dtype=lam.dtype, device=lam.device)) & ~st["exited"]
            st["exit_step"][hit] = t
            st["exited"] = st["exited"] | hit
        st["t"] = t + 1

    handles = [m.norm.register_forward_hook(norm_hook)]
    for j, layer in enumerate(m.layers):
        handles.append(layer.self_attn.k_proj.register_forward_hook(kv_hook(("k", j))))
        handles.append(layer.self_attn.v_proj.register_forward_hook(kv_hook(("v", j))))
    try:
        with torch.no_grad():
            _, hs, _ = m(input_ids=ids, use_cache=False)
            stacked = torch.stack(hs, 0)[:, 0]  # (K, T, H)
            sel = stacked.gather(0, st["exit_step"].view(1, T, 1).expand(1, T, stacked.shape[-1]))[0]
            logits = hf.lm_head(sel)
            if mode == "select":  # cross-check the exit loop against the released code path
                ref = hf(input_ids=ids, use_cache=False, exit_threshold=q).logits[0]
                same = (ref.argmax(-1) == logits.argmax(-1)).float().mean().item()
                print(f"select reference vs modeling_ouro exit_threshold: argmax agreement {same:.4f}, "
                      f"max |logit diff| {(ref.float() - logits.float()).abs().max().item():.3g}")
    finally:
        for h in handles:
            h.remove()
    return st["exit_step"], logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--qs", default="0.0,0.3,0.5,0.7,0.9,1.0")
    ap.add_argument("--n_problems", type=int, default=6)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--modes", default="real,select")
    ap.add_argument("--lam_check", action="store_true",
                    help="also prefill prompt+generation in vLLM (q=1) and compare per-token gate lambdas with HF")
    args = ap.parse_args()
    qs = [float(x) for x in args.qs.split(",")]
    modes = args.modes.split(",")
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    ouro_exit_gate.patch_vllm()
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    rows = load_problems("dapo17k_eval512", args.n_problems)
    prompts = [build_prompt(r["problem"], tok) for r in rows]
    llm = LLM(model=make_depth_model_dir(args.model_path, 4, args.out_dir), tokenizer=args.model_path,
              trust_remote_code=True, dtype=args.dtype, gpu_memory_utilization=0.5, max_model_len=4096,
              enforce_eager=not args.compiled, seed=0, enable_prefix_caching=False)
    gate_w = ouro_exit_gate._STATE[0].early_exit_gate.weight.detach().float().cpu()
    reqs, sps, owners = [], [], []
    for i, p in enumerate(prompts):
        for m in modes:
            for q in qs:
                sp = SamplingParams(n=1, temperature=0.0, max_tokens=args.max_tokens)
                sp.extra_args = {"exit_q": q, "exit_mode": m, "exit_slot": len(owners) + 1}
                reqs.append(p); sps.append(sp); owners.append((i, m, q))
    ouro_exit_gate.reset_counts()
    outs = llm.generate(reqs, sps)
    counts = ouro_exit_gate.read_counts(range(1, len(owners) + 1))
    gens = [(i, m, q, list(o.prompt_token_ids), list(o.outputs[0].token_ids), counts[s + 1])
            for s, ((i, m, q), o) in enumerate(zip(owners, outs))]
    lam_v = {}
    if args.lam_check:  # one request per call so rows of the debug buffer are that sequence's tokens
        for i, m, q, p_ids, g_ids, _ in gens:
            if m == "select" and q == 1.0:
                sp = SamplingParams(n=1, temperature=0.0, max_tokens=1)
                sp.extra_args = {"exit_q": 1.0, "exit_mode": "select", "exit_slot": 0}
                llm.generate([{"prompt_token_ids": p_ids + g_ids}], [sp], use_tqdm=False)
                lam_v[i] = ouro_exit_gate._STATE[0].exit_dbg[:len(p_ids) + len(g_ids), :3].cpu().clone()
    del llm
    torch.cuda.empty_cache()

    hf = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=getattr(torch, args.dtype),
                                              attn_implementation="sdpa").cuda().eval()
    print("gate weight max |vllm - hf|:", (gate_w - hf.model.early_exit_gate.weight.float().cpu()).abs().max().item())
    report = []
    for i, m, q, p_ids, g_ids, _ in gens:
        if i in lam_v and m == "select" and q == 1.0:
            ids = torch.tensor([p_ids + g_ids], device="cuda")
            with torch.no_grad():
                _, _, gl = hf.model(input_ids=ids, use_cache=False)
            lh = torch.stack([torch.sigmoid(g[0, :, 0].float()) for g in gl[:3]], 1).cpu()
            lv = lam_v[i]
            d = (lv - lh)
            cdf = lambda L: 1 - torch.cumprod(1 - L, 1)  # noqa: E731
            print(json.dumps({"lam_check_problem": i, "mean_lam_hf": lh.mean(0).tolist(), "mean_lam_vllm": lv.mean(0).tolist(),
                              "mean_diff": d.mean(0).tolist(), "max_abs_diff": d.abs().max(0).values.tolist(),
                              "mean_cdf_hf": cdf(lh).mean(0).tolist(), "mean_cdf_vllm": cdf(lv).mean(0).tolist()}))
    for i, m, q, p_ids, g_ids, c in gens:
        ids = torch.tensor([p_ids + g_ids], device="cuda")
        exit_step, logits = hf_reference(hf, ids, q, m)
        P = len(p_ids)
        sel = slice(P - 1, P - 1 + len(g_ids))
        hf_counts = torch.bincount(exit_step[sel], minlength=4).tolist()
        agree = (logits[sel].argmax(-1) == torch.tensor(g_ids, device="cuda")).float().mean().item()
        first_diff = next((n for n, (a, b) in enumerate(zip(logits[sel].argmax(-1).tolist(), g_ids)) if a != b), None)
        vd = sum((d + 1) * x for d, x in enumerate(c)) / max(sum(c), 1)
        hd = sum((d + 1) * x for d, x in enumerate(hf_counts)) / max(sum(hf_counts), 1)
        report.append({"problem": i, "mode": m, "q": q, "n_tokens": len(g_ids), "vllm_counts": [int(x) for x in c],
                       "hf_counts": hf_counts, "vllm_mean_depth": round(vd, 3), "hf_mean_depth": round(hd, 3),
                       "greedy_agree": round(agree, 4), "first_disagree": first_diff})
        print(json.dumps(report[-1]))
    json.dump(report, open(os.path.join(args.out_dir, f"verify_{args.dtype}_{'compiled' if args.compiled else 'eager'}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
