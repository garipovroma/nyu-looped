"""Ouro's exit gate in a teacher-forced HF/torch forward, for ouro -> fair distillation.

Same rule as the vLLM patch (adaptive_depth/common/ouro_exit_gate.py), on one full sequence at once:
lambda_t = sigmoid(gate(norm(h_t))), p_t = lambda_t * prod_{s<t}(1 - lambda_s); a token exits at the first loop
whose CDF reaches q (bf16 arithmetic, as modeling_ouro.py), the last loop always exits.

    mode "ouro" (= ouro_impl, vLLM exit_mode "select"): all loops run for every token and write their own K/V;
                 the logits come from the token's exit loop.
    mode "fair" (= fair_impl, vLLM exit_mode "real"): after a token exits at loop d, the K/V it shows to the
                 attention of loops d+1..K is its loop-d K/V (every layer). Its own deeper computation is
                 discarded (it still runs, batched, but nothing reads it).

The exit decisions carry no gradient and the gate gets none. Parameters may be fp32 (master weights): every op
casts them to `dtype`, so a bf16 forward from fp32 weights is numerically a bf16 model's forward.

    out = exit_forward(model, input_ids, q=0.2, mode="fair")       # out.hidden: exit-loop states (1, T, H)
    logits = lm_logits(model, out.hidden)
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ExitOut:
    hidden: torch.Tensor      # (1, T, hidden) normed state of each token's exit loop
    exit_step: torch.Tensor   # (T,) 0-based exit loop


def _rms(x, norm, dt):
    """OuroRMSNorm: normalize in fp32, cast back, scale by the weight (in the model dtype)."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    return norm.weight.to(dt) * xf.to(dt)


def _lin(x, mod, dt):
    return F.linear(x, mod.weight.to(dt), None if mod.bias is None else mod.bias.to(dt))


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _layer(layer, h, cos, sin, frozen, ck, cv, dt):
    """OuroDecoderLayer.forward on (1, T, H) with full causal attention. frozen (T,) bool or None: those tokens'
    K/V are replaced by (ck, cv). Returns (h, k, v), k/v after RoPE and replacement, (1, nH, T, D)."""
    attn = layer.self_attn
    T = h.shape[1]
    residual = h
    x = _rms(h, layer.input_layernorm, dt)
    q = _lin(x, attn.q_proj, dt).view(1, T, -1, attn.head_dim).transpose(1, 2)
    k = _lin(x, attn.k_proj, dt).view(1, T, -1, attn.head_dim).transpose(1, 2)
    v = _lin(x, attn.v_proj, dt).view(1, T, -1, attn.head_dim).transpose(1, 2)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    q = q * c + _rotate_half(q) * s
    k = k * c + _rotate_half(k) * s
    if frozen is not None:
        m = frozen.view(1, 1, T, 1)
        k = torch.where(m, ck, k)
        v = torch.where(m, cv, v)
    if attn.num_key_value_groups > 1:
        kk = k.repeat_interleave(attn.num_key_value_groups, dim=1)
        vv = v.repeat_interleave(attn.num_key_value_groups, dim=1)
    else:
        kk, vv = k, v
    o = F.scaled_dot_product_attention(q, kk, vv, is_causal=True, scale=attn.scaling)
    o = _lin(o.transpose(1, 2).reshape(1, T, -1), attn.o_proj, dt)
    h = residual + _rms(o, layer.input_layernorm_2, dt)
    residual = h
    x = _rms(h, layer.post_attention_layernorm, dt)
    mlp = layer.mlp
    x = _lin(F.silu(_lin(x, mlp.gate_proj, dt)) * _lin(x, mlp.up_proj, dt), mlp.down_proj, dt)
    h = residual + _rms(x, layer.post_attention_layernorm_2, dt)
    return h, k, v


def _layer_frozen(layer, h, cos, sin, frozen, ck, cv, dt):  # checkpoint needs a positional signature
    return _layer(layer, h, cos, sin, frozen, ck, cv, dt)


def exit_forward(model, input_ids: torch.Tensor, q: float, mode: str = "fair", force: int = 0,
                 dtype: torch.dtype = torch.bfloat16, grad_ckpt: bool = False,
                 n_loops: Optional[int] = None) -> ExitOut:
    """model: OuroForCausalLM (HF). input_ids (T,) or (1, T). q: exit threshold. force > 0: every token exits at
    loop `force` (test hook, as the vLLM exit_force). n_loops: loops in the engine (default config)."""
    assert mode in ("fair", "ouro"), mode
    m = model.model
    ids = input_ids.view(1, -1)
    T = ids.shape[1]
    K = n_loops or m.total_ut_steps
    dev = ids.device
    h = F.embedding(ids, m.embed_tokens.weight).to(dtype)
    pos = torch.arange(T, device=dev).unsqueeze(0)
    cos, sin = m.rotary_emb(h, pos)
    cos, sin = cos.to(dtype), sin.to(dtype)

    exited = torch.zeros(T, dtype=torch.bool, device=dev)
    exit_step = torch.full((T,), K - 1, dtype=torch.long, device=dev)
    q_lo = torch.tensor(q, dtype=dtype, device=dev)
    remaining = None
    cdf = torch.zeros(T, dtype=torch.float32, device=dev)
    carry = [(None, None)] * len(m.layers)
    out = None
    for t in range(K):
        frozen = exited.clone() if (mode == "fair" and t > 0) else None
        for j, layer in enumerate(m.layers):
            ck, cv = carry[j]
            if grad_ckpt and torch.is_grad_enabled():
                h, k, v = checkpoint(_layer_frozen, layer, h, cos, sin, frozen, ck, cv, dtype, use_reentrant=False)
            else:
                h, k, v = _layer(layer, h, cos, sin, frozen, ck, cv, dtype)
            carry[j] = (k, v)
        h = _rms(h, m.norm, dtype)
        out = h if out is None else torch.where(exited.view(1, T, 1), out, h)
        if t < K - 1:
            with torch.no_grad():
                lam = torch.sigmoid(_lin(h.detach(), m.early_exit_gate, dtype).view(T))
                if remaining is None:
                    remaining = torch.ones_like(lam)
                cdf = cdf + (lam * remaining).float()
                remaining = remaining * (1.0 - lam)
                hit = (cdf.to(dtype) >= q_lo) if force <= 0 else torch.full_like(exited, force == t + 1)
                hit = hit & ~exited
                exit_step = torch.where(hit, torch.full_like(exit_step, t), exit_step)
                exited = exited | hit
    return ExitOut(hidden=out, exit_step=exit_step)


def lm_logits(model, hidden, dtype=torch.bfloat16):
    return _lin(hidden, model.lm_head, dtype)


def reverse_kl(model_s, hid_s, logits_t, chunk: int = 1024, dtype=torch.bfloat16):
    """Per-position KL(p_s || p_t) over the full vocab, shape (N,). hid_s: (N, H) student exit-loop states (with
    grad); logits_t: (N, vocab) teacher logits (no grad). Chunked + checkpointed so the student's (N, vocab)
    logits are never all in memory."""
    def piece(hs, lt):
        ls = torch.log_softmax(lm_logits(model_s, hs, dtype).float(), -1)
        lt = torch.log_softmax(lt.float(), -1)
        return (ls.exp() * (ls - lt)).sum(-1)
    out = []
    for a in range(0, hid_s.shape[0], chunk):
        hs, lt = hid_s[a:a + chunk], logits_t[a:a + chunk].detach()
        out.append(checkpoint(piece, hs, lt, use_reentrant=False) if hs.requires_grad else piece(hs, lt))
    return torch.cat(out)


@torch.no_grad()
def teacher_logits(teacher, input_ids, q):
    """ouro_impl teacher = HF Ouro's own threshold mode (modeling_ouro.py exit_threshold): all loops for every
    token, logits from each token's exit loop. (1, T) -> (T, vocab)."""
    return teacher(input_ids=input_ids.view(1, -1), exit_threshold=q, use_cache=False).logits[0]
