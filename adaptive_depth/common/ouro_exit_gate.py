"""Ouro's learned early-exit gate (Q-exit) in vLLM, with a per-request threshold q and per-sample depth counts.

Ouro has `early_exit_gate` (Linear(hidden, 1)) applied to the normed hidden state after each loop t:
lambda_t = sigmoid(gate(h_t)), exit pdf p_t = lambda_t * prod_{s<t}(1 - lambda_s) (the last loop takes the
remaining mass), and the HF model's threshold mode exits each token at the first loop whose CDF reaches q
(never reached -> last loop). That is what modeling_ouro.py does with `exit_threshold`; our configs disable
it with early_exit_threshold 1.0. Small q exits early, q = 1 is (numerically) always the last loop.

Real early exit: a token that exits at loop t gets no computation after loop t. Its K/V at loop t (every layer)
is what the deeper loops' KV caches hold for it, so later tokens attending at loop s > t see the token's exit-loop
state, never states it would not have computed. (In the batch the token still runs all K loops for convenience,
but everything it computes after its exit loop is discarded: its output, its deeper K/V and its gate values.)
Prompt tokens are gated the same way.

extra_args["exit_mode"] = "select" instead reproduces Ouro's released HF threshold mode (modeling_ouro.py): every
token runs all loops and writes all loops' K/V; the gate only picks which loop's output gives the logits. Its
compute counted the same way (exit depth) is nominal, not real. Default "real". Compute = exit depth per token, the same accounting as the fixed-depth sweep
(n_tokens * k).

    patch_vllm()                 exit-gate forward + per-request q (SamplingParams.extra_args["exit_q"]; missing
                                 or q >= 1 -> all loops) + per-request counters keyed by extra_args["exit_slot"]
    read_counts(slot)            {depth: number of generated-token forwards that exited there}

Counting: a forward at position >= prompt_len - 1 produces a generated token, so the counters sum the exit
depth of exactly n_generated forwards per sample (the fixed-depth sweep's forward_passes = n_tokens * k).
The engine must live in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0).
Build the engine with enable_prefix_caching=False: under real exit a prompt's KV cache depends on q/mode, so
prefix-cache hits across requests with different q/mode would reuse wrong K/V.
"""

import os

import numpy as np
import torch

MAX_SLOTS = 1 << 16
_STATE = []
_COUNTED_HI = {}  # req_id -> highest position already counted (dedupes preemption recompute)  # (q buffer, slot buffer, count weight buffer, counts) of live models


def _layer_forward(layer, positions, hidden_states, t, residual, done, carry):
    """vLLM OuroDecoderLayer.forward, with K/V of exited tokens (done) replaced by their carried exit-loop K/V."""
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    attn = layer.self_attn
    qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = attn.rotary_emb(positions, q, k)
    if carry is not None:
        k = torch.where(done, carry[0], k)
        v = torch.where(done, carry[1], v)
    else:
        k, v = k.clone(), v.clone()
    out = attn.attn[t](q, k, v)
    hidden_states, _ = attn.o_proj(out)
    hidden_states = layer.input_layernorm_2(hidden_states)
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    hidden_states = layer.mlp(hidden_states)
    hidden_states = layer.post_attention_layernorm_2(hidden_states)
    return hidden_states, residual, (k, v)


SWITCH_POS = 4096  # absolute position where the 2to3 / 3to2 schedules switch depth


def schedule_depth(name, pos, slot):
    """Forced depth of generated tokens (positions pos) under a per-token schedule (extra_args["exit_schedule"]).
    Same schedules as the TML-d24-varloop-research per-token runs; prompt tokens get all loops (set by the caller)."""
    if name in ("2to3", "3to2"):
        a, b = int(name[0]), int(name[-1])
        return np.where(pos < SWITCH_POS, a, b)
    if name == "uniform":  # uniform 1..4, a hash of (position, request slot)
        h = pos.astype(np.uint64) * np.uint64(2654435761) + slot.astype(np.uint64) * np.uint64(40503) + np.uint64(12345)
        h = ((h ^ (h >> np.uint64(15))) * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
        return (1 + (h ^ (h >> np.uint64(13))) % np.uint64(4)).astype(np.int64)
    raise ValueError(f"unknown exit_schedule {name!r}")


def patch_vllm():
    from vllm.model_executor.models import ouro as vllm_ouro
    from vllm.v1.worker import gpu_model_runner

    model_cls = vllm_ouro.OuroModel
    if getattr(model_cls, "_exit_gate_patched", False):
        return
    orig_init = model_cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        vllm_config = kwargs.get("vllm_config", args[0] if args else None)
        size = vllm_config.scheduler_config.max_num_batched_tokens + 1024
        self.register_buffer("exit_q", torch.ones(size, dtype=torch.float32), persistent=False)
        self.register_buffer("exit_slot", torch.zeros(size, dtype=torch.int64), persistent=False)
        self.register_buffer("exit_w", torch.zeros(size, dtype=torch.float32), persistent=False)
        self.register_buffer("exit_real", torch.ones(size, dtype=torch.bool), persistent=False)
        # Test hook: extra_args["exit_force"] = d exits every token at loop d (0 = use the gate).
        self.register_buffer("exit_force", torch.zeros(size, dtype=torch.int64), persistent=False)
        # Debug (verify_exit_gate.py --lam_check, eager only): per-token gate lambda of the last forward.
        self.exit_dbg = torch.zeros(size, self.total_ut_steps) if os.environ.get("EXIT_GATE_DEBUG") else None
        self.register_buffer("exit_counts", torch.zeros(MAX_SLOTS * self.total_ut_steps, dtype=torch.float32),
                             persistent=False)
        _STATE.append(self)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        n = hidden_states.shape[0]
        q = self.exit_q[:n]
        K = self.total_ut_steps
        dev = hidden_states.device
        exit_step = torch.full((n,), K - 1, dtype=torch.int64, device=dev)
        exited = torch.zeros(n, dtype=torch.bool, device=dev)
        # Same arithmetic as modeling_ouro.py's threshold mode: bf16 lambda, pdf and remaining mass; cumsum of the
        # bf16 pdf (fp32 accumulate, bf16 result, as torch.cumsum on bf16); compared with q cast to bf16.
        q_lo = q.to(hidden_states.dtype)
        remaining = None
        cdf_acc = torch.zeros(n, dtype=torch.float32, device=dev)
        real = self.exit_real[:n].unsqueeze(-1)
        carry = [None] * len(self.layers)  # per layer: (k, v) after RoPE at each token's latest computed loop
        output = None
        for t in range(K):
            done = exited.unsqueeze(-1)  # exited at a loop < t
            frozen = done & real  # real exit: K/V frozen at the exit loop; "select" mode keeps computing them
            residual = None
            for j, layer in enumerate(self.layers[self.start_layer : self.end_layer]):
                hidden_states, residual, carry[j] = _layer_forward(layer, positions, hidden_states, t, residual,
                                                                   frozen, carry[j])
            hidden_states, _ = self.norm(hidden_states, residual)
            # clone: the next loop's fused add-RMSNorm (custom op, eager mode) updates this tensor in place
            output = hidden_states.clone() if output is None else torch.where(done, output, hidden_states)
            if t < K - 1:
                lam = torch.sigmoid(self.early_exit_gate(hidden_states)[0].squeeze(-1))
                if self.exit_dbg is not None:
                    self.exit_dbg = self.exit_dbg.to(lam.device)
                    self.exit_dbg[:n, t] = lam.float()
                if remaining is None:
                    remaining = torch.ones_like(lam)
                cdf_acc = cdf_acc + (lam * remaining).float()
                remaining = remaining * (1.0 - lam)
                force = self.exit_force[:n]
                hit = torch.where(force > 0, force == t + 1, cdf_acc.to(lam.dtype) >= q_lo) & ~exited
                exit_step = torch.where(hit, torch.full_like(exit_step, t), exit_step)
                exited = exited | hit
        self.exit_counts.index_add_(0, self.exit_slot[:n] * K + exit_step, self.exit_w[:n])
        return output

    model_cls.__init__ = __init__
    model_cls.forward = forward
    model_cls._exit_gate_patched = True

    runner_cls = gpu_model_runner.GPUModelRunner
    orig_prepare = runner_cls._prepare_inputs

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens_np, *args, **kwargs):
        result = orig_prepare(self, scheduler_output, num_scheduled_tokens_np, *args, **kwargs)
        if _STATE:
            n_req = self.input_batch.num_reqs
            qs, slots, reals, forces, cfrom, sw_at, sw_d, scheds = [], [], [], [], [], [], [], []
            for req_id in self.input_batch.req_ids[:n_req]:
                sp = self.requests[req_id].sampling_params
                extra = (sp.extra_args or {}) if sp is not None else {}
                qs.append(float(extra.get("exit_q", 1.0)))
                slots.append(int(extra.get("exit_slot", 0)))
                reals.append(extra.get("exit_mode", "real") == "real")
                forces.append(int(extra.get("exit_force", 0)))
                cfrom.append(int(extra.get("exit_count_from", -1)))  # recount: count from this position, not prompt end
                # depth switch: [S, d_after] -> exit_force applies to the first S generated tokens (and the prompt),
                # d_after from the forward that produces generated token S on
                sw = extra.get("exit_force_switch") or [-1, 0]
                sw_at.append(int(sw[0])); sw_d.append(int(sw[1]))
                scheds.append(extra.get("exit_schedule", ""))  # per-token depth schedule, prompt at all loops
            total = int(num_scheduled_tokens_np.sum())
            req_idx = np.repeat(np.arange(n_req), num_scheduled_tokens_np)
            pos = self.positions.np[:total] if hasattr(self.positions, "np") else self.positions_np[:total]
            prompt_len = self.input_batch.num_prompt_tokens[:n_req][req_idx]
            cf = np.asarray(cfrom, dtype=np.int64)[req_idx]
            prompt_len = np.where(cf >= 0, cf + 1, prompt_len)
            # Count each generated-token position once per request: after a preemption vLLM recomputes the
            # request's prompt + generated tokens, and those re-run positions must not be counted again.
            req_ids = list(self.input_batch.req_ids[:n_req])
            hi = np.asarray([_COUNTED_HI.get(r, -1) for r in req_ids], dtype=np.int64)[req_idx]
            w = ((pos >= prompt_len - 1) & (pos > hi)).astype(np.float32)
            if total:
                ends = np.cumsum(num_scheduled_tokens_np[:n_req]) - 1
                for r, e, n_s in zip(req_ids, ends, num_scheduled_tokens_np[:n_req]):
                    if n_s > 0:
                        _COUNTED_HI[r] = max(_COUNTED_HI.get(r, -1), int(pos[e]))
            q_tok = np.asarray(qs, dtype=np.float32)[req_idx]
            # the forward at position p produces generated token p - (prompt_len - 1)
            sw_abs = self.input_batch.num_prompt_tokens[:n_req][req_idx] - 1 + np.asarray(sw_at, dtype=np.int64)[req_idx]
            force_tok = np.asarray(forces, dtype=np.int64)[req_idx]
            force_tok = np.where((np.asarray(sw_at)[req_idx] >= 0) & (pos >= sw_abs),
                                 np.asarray(sw_d, dtype=np.int64)[req_idx], force_tok)
            slot_tok = np.asarray(slots, dtype=np.int64)[req_idx]
            sched_tok = np.asarray(scheds, dtype=object)[req_idx]
            all_loops = _STATE[0].total_ut_steps
            for name in set(scheds) - {""}:
                d = np.where(pos < self.input_batch.num_prompt_tokens[:n_req][req_idx], all_loops,
                             schedule_depth(name, pos, slot_tok))
                force_tok = np.where(sched_tok == name, d, force_tok)
            for m in _STATE:
                m.exit_q.fill_(1.0)
                m.exit_w.zero_()
                m.exit_q[:total].copy_(torch.from_numpy(q_tok))
                m.exit_slot[:total].copy_(torch.from_numpy(slot_tok))
                m.exit_w[:total].copy_(torch.from_numpy(w))
                m.exit_force.zero_()
                m.exit_force[:total].copy_(torch.from_numpy(force_tok))
                m.exit_real.fill_(True)
                m.exit_real[:total].copy_(torch.from_numpy(np.asarray(reals, dtype=bool)[req_idx]))
        return result

    runner_cls._prepare_inputs = _prepare_inputs


def reset_counts():
    _COUNTED_HI.clear()
    for m in _STATE:
        m.exit_counts.zero_()


def read_counts(slots):
    """{slot: [count at depth 1..K]} summed over live models (one per process without TP)."""
    out = {}
    for m in _STATE:
        K = m.total_ut_steps
        c = m.exit_counts.view(MAX_SLOTS, K)[torch.as_tensor(list(slots), device=m.exit_counts.device)].cpu()
        for s, row in zip(slots, c.tolist()):
            out[s] = [a + b for a, b in zip(out.get(s, [0.0] * K), row)]
    return out
