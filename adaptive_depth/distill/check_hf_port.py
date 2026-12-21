#!/usr/bin/env python3
"""Sanity checks of the HF exit-gate port (ouro_exit_hf.py) against HF Ouro itself, fp32. All must pass before
training.

  1. ouro mode == modeling_ouro threshold mode (exit_threshold=q): exit loops and logits.
  2. q = 1, both modes == plain HF forward (4 loops).
  3. forced exit at d, both modes == HF with total_ut_steps = d.
  4. fair mode == a slow token-by-token reference built from HF's own decoder layers and KV cache, where a
     token that exited at loop d appends its loop-d K/V to the caches of loops d+1..K (independent of the batched
     torch.where implementation; also checks causality).
  5. plumbing: KL(student || teacher) = 0 when student == teacher; the gate gets no gradient, the layers do.

    python adaptive_depth/distill/check_hf_port.py --traj <traj.jsonl>   # sequences: prompt + response
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ouro_exit_hf import exit_forward, lm_logits, reverse_kl, teacher_logits  # noqa: E402

MODEL = "/path/to/models/Ouro-1.4B-Thinking"
RESULTS = []


def report(name, ok, detail):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def hf_exit_steps(model, ids, q):
    """Exit loops as modeling_ouro's exit_threshold branch computes them."""
    _, _, gates = model.model(input_ids=ids.view(1, -1), use_cache=False)
    rem = torch.ones_like(gates[0].squeeze(-1))
    pdf = []
    for i, g in enumerate(gates):
        lam = torch.sigmoid(g.squeeze(-1))
        if i < len(gates) - 1:
            pdf.append(lam * rem)
            rem = rem * (1.0 - lam)
        else:
            pdf.append(rem)
    cdf = torch.cumsum(torch.stack(pdf, 2), 2)
    mask = cdf >= q
    steps = torch.argmax(mask.float(), 2)
    steps[~mask.any(2)] = len(gates) - 1
    return steps.view(-1)


@torch.no_grad()
def token_by_token_fair(model, ids, q):
    """Reference real exit: one token at a time through HF's decoder layers and UniversalTransformerCache."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    Cache = get_class_from_dynamic_module("modeling_ouro.UniversalTransformerCache", MODEL)
    m = model.model
    K, L = m.total_ut_steps, len(m.layers)
    cache = Cache(K * L)
    ids = ids.view(1, -1)
    T = ids.shape[1]
    logits, steps = [], []
    for i in range(T):
        h = m.embed_tokens(ids[:, i:i + 1])
        pos = torch.tensor([[i]], device=ids.device)
        pe = m.rotary_emb(h, pos)
        exit_t, rem, cdf, out = None, None, 0.0, None
        for t in range(K):
            if exit_t is not None:  # exited: append its exit-loop K/V to this loop's caches
                for j in range(L):
                    src = exit_t * L + j
                    cache.update(cache.key_cache[src][:, :, -1:], cache.value_cache[src][:, :, -1:], t * L + j)
                continue
            for layer in m.layers:
                h = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True,
                          cache_position=pos.view(-1), position_embeddings=pe, current_ut=t)
            h = m.norm(h)
            out = h
            if t < K - 1:
                lam = torch.sigmoid(m.early_exit_gate(h)).item()
                rem = 1.0 if rem is None else rem
                cdf += lam * rem
                rem *= 1.0 - lam
                if cdf >= q:
                    exit_t = t
            else:
                exit_t = t
        logits.append(model.lm_head(out)[0, 0])
        steps.append(exit_t)
    return torch.stack(logits), torch.tensor(steps, device=ids.device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj", required=True)
    p.add_argument("--n_seq", type=int, default=2)
    p.add_argument("--max_len", type=int, default=400)
    p.add_argument("--ref_len", type=int, default=160, help="tokens for the slow token-by-token check")
    args = p.parse_args()
    from transformers import AutoModelForCausalLM
    dev = "cuda"
    f32 = torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=f32,
                                                 attn_implementation="sdpa").to(dev).eval()
    rows = [json.loads(l) for l in open(args.traj)][: args.n_seq]
    seqs = [torch.tensor((r["prompt_ids"] + r["response_ids"])[: args.max_len], device=dev) for r in rows]
    tol = 2e-3  # fp32 logits, different op order (fused SDPA vs HF path)

    with torch.no_grad():
        for s_i, ids in enumerate(seqs):
            # 1. ouro mode == modeling_ouro exit_threshold
            for q in (0.01, 0.05, 0.2, 0.5):
                ref = model(input_ids=ids.view(1, -1), exit_threshold=q, use_cache=False).logits[0]
                ref_steps = hf_exit_steps(model, ids, q)
                o = exit_forward(model, ids, q, "ouro", dtype=f32)
                d = (lm_logits(model, o.hidden, f32)[0] - ref).abs().max().item()
                same = (o.exit_step == ref_steps).float().mean().item()
                report(f"1 seq{s_i} ouro==HF threshold q={q}", d < tol and same == 1.0,
                       f"max|dlogit| {d:.2e}, exit loops equal {same:.4f}, mean depth {o.exit_step.float().mean() + 1:.2f}")
            # 2. q = 1 == plain 4-loop forward
            ref = model(input_ids=ids.view(1, -1), use_cache=False).logits[0]
            for mode in ("ouro", "fair"):
                o = exit_forward(model, ids, 1.0, mode, dtype=f32)
                d = (lm_logits(model, o.hidden, f32)[0] - ref).abs().max().item()
                report(f"2 seq{s_i} {mode} q=1 == k4", d < tol and bool((o.exit_step == 3).all()), f"max|dlogit| {d:.2e}")
            # 3. forced exit at d == HF with d loops
            for dd in (1, 2, 3):
                model.model.total_ut_steps = dd
                ref = model(input_ids=ids.view(1, -1), use_cache=False).logits[0]
                model.model.total_ut_steps = 4
                for mode in ("ouro", "fair"):
                    o = exit_forward(model, ids, 0.5, mode, force=dd, dtype=f32)
                    d = (lm_logits(model, o.hidden, f32)[0] - ref).abs().max().item()
                    report(f"3 seq{s_i} {mode} force d={dd} == k{dd}", d < tol, f"max|dlogit| {d:.2e}")
            # 4. fair == token-by-token reference (mixed exit loops)
            ids_r = ids[: args.ref_len]
            for q in (0.01, 0.2, 0.5):
                ref_logits, ref_steps = token_by_token_fair(model, ids_r, q)
                o = exit_forward(model, ids_r, q, "fair", dtype=f32)
                same = (o.exit_step == ref_steps).float().mean().item()
                d = (lm_logits(model, o.hidden, f32)[0] - ref_logits).abs().max().item()
                hist = torch.bincount(ref_steps, minlength=4).tolist()
                report(f"4 seq{s_i} fair==token-by-token q={q}", d < tol and same == 1.0,
                       f"max|dlogit| {d:.2e}, exit loops equal {same:.4f}, exit-loop histogram {hist}")
                if q == 0.2:  # the copy rule must matter: fair differs from ouro when exits are mixed
                    o2 = exit_forward(model, ids_r, q, "ouro", dtype=f32)
                    d2 = (lm_logits(model, o2.hidden, f32)[0] - ref_logits).abs().max().item()
                    report(f"4b seq{s_i} fair != ouro at q={q}", d2 > 1e-1, f"max|dlogit| fair vs ouro {d2:.2e}")

    # 5. plumbing as in training: student = fp32 master weights computed in bf16 (port), teacher = HF bf16 model
    #    in its own threshold mode.
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").to(dev).eval()
    ids = seqs[0][:256]
    model.zero_grad(set_to_none=True)
    model.model.early_exit_gate.requires_grad_(False)
    lt = teacher_logits(teacher, ids, 0.2)
    s = exit_forward(model, ids, 0.2, "ouro", dtype=torch.bfloat16, grad_ckpt=True)
    kl = reverse_kl(model, s.hidden[0], lt)
    report("5 student in ouro mode == HF bf16 teacher (KL=0)", kl.mean().item() < 1e-3,
           f"mean per-token KL {kl.mean().item():.2e}, max {kl.max().item():.2e}")
    s = exit_forward(model, ids, 0.2, "fair", dtype=torch.bfloat16, grad_ckpt=True)
    kl = reverse_kl(model, s.hidden[0], lt).sum()
    kl.backward()
    g_gate = model.model.early_exit_gate.weight.grad
    g_layer = model.model.layers[0].self_attn.q_proj.weight.grad
    report("5 gradients", g_gate is None and g_layer is not None and g_layer.abs().sum() > 0,
           f"KL fair vs ouro {kl.item():.3f} (sum over {ids.numel()} tokens), gate grad {g_gate}, "
           f"layer grad norm {0 if g_layer is None else g_layer.norm().item():.2e}")

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed", flush=True)
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
