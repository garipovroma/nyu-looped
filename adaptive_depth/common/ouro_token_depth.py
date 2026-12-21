"""Token-level depth policy for Ouro in vLLM (verl rollouts), with real early exit.

Generated token g (g = 0, 1, ...) is the input of forward position p = P - 1 + g + ... ; more precisely the
forward at position p (P = prompt length) produces generated token g = p - (P - 1). Its number of loops is
decided from the FINAL state of the previous position, the exit-loop normed state that sampled the token:

    d_p ~ pi(. | z_{p-1}),  pi(k | z) = softmax(W z + b),  z_{p-1} = output state of position p - 1
    (inverse CDF with u = hash(request seed, p), so a rerun draws the same u)

The forward at P - 1 (the last prompt token, g = 0) and all prompt positions run all K loops. At the end of each
forward, every position with g >= 0 samples the depth of position p + 1 from its own output state and stores it
in a per-request record; the next decode step reads it. A recorded depth is never overwritten, so when vLLM
recomputes a preempted request the same depths are reused.

Loops d_p+1..K are "real exit" (fair): the token's output comes from loop d_p, and the deeper loops' KV caches
hold its loop-d_p K/V, so later tokens attending at loop s > d_p never see states it did not compute (same
mechanics as ouro_exit_gate.py on branch exp/exit-gate-sweep).

Per request (SamplingParams.extra_args):
    tok_policy  True: generated tokens use the head            tok_slot  record row (0 .. MAX_SLOTS-1)
    tok_seed    int seed of u_t                                 tok_force d > 0: every position at d loops (tests)
    tok_scatter [d, f] with tok_force: fraction f of generated positions (g >= 1) at d loops instead (tests)
Env OURO_TOK_SELECT=1: select semantics (no K/V freezing; the depth only picks the output loop).
Record row g holds the depth (int8) the forward producing generated token g ran at (row 0 = K); read_records()
returns them.

    patch_vllm()            the model and GPUModelRunner._prepare_inputs (engine in this process)
    set_head(W, b)          copy the head into every live model (all requests share it)
    patch_verl_rollout()    vLLMRollout.generate_sequences: head from meta_info["tok_head"], per-sample seeds
                            from batch["tok_seed"], returns batch["ut_depth_tok"] (B, response_length) int8,
                            0 on padding
Build the engine with enable_prefix_caching=False.
"""

import contextlib
import os
import sys

import numpy as np
import torch

MAX_SLOTS = 2048
MAX_GEN = 16384 + 64
READ_ZERO = MAX_SLOTS * MAX_GEN
DUMP = MAX_SLOTS * MAX_GEN + 1
_MODELS = []
# OURO_TOK_SELECT=1: "select" (unfair) semantics, every token computes all K loops' K/V; depth only picks the output
SELECT = os.environ.get("OURO_TOK_SELECT", "0") == "1"
_HEAD = {}  # last head set in this process: {"W": (n_depths, H) fp32 tensor, "b": (n_depths,)}


def uniforms(seed, pos):
    """u in [0, 1) per (seed, position): splitmix64 of seed * 2^20 + pos. seed, pos: int64 arrays."""
    x = (np.asarray(seed, dtype=np.uint64) * np.uint64(1 << 20) + np.asarray(pos, dtype=np.uint64)
         + np.uint64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return ((x >> np.uint64(11)).astype(np.float64) / float(1 << 53)).astype(np.float32)


def sample_from_probs(p, u):
    """Depth index (0-based) by inverse CDF: number of cumulative probabilities (except the last) below u."""
    return (torch.cumsum(p, dim=-1)[..., :-1] < u.unsqueeze(-1)).sum(-1)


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


def patch_vllm(n_depths=4):
    from vllm.model_executor.models import ouro as vllm_ouro
    from vllm.v1.worker import gpu_model_runner

    model_cls = vllm_ouro.OuroModel
    if getattr(model_cls, "_token_depth_patched", False):
        return
    if getattr(model_cls, "_ut_depth_patched", False) or getattr(model_cls, "_exit_gate_patched", False):
        raise RuntimeError("OuroModel already patched by ouro_depth / ouro_exit_gate")
    orig_init = model_cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        vllm_config = kwargs.get("vllm_config", args[0] if args else None)
        size = vllm_config.scheduler_config.max_num_batched_tokens + 1024
        hidden = self.config.hidden_size
        if n_depths != self.total_ut_steps:
            raise ValueError(f"token depth policy over {n_depths} depths, model has {self.total_ut_steps} loops")
        self.register_buffer("tok_u", torch.zeros(size, dtype=torch.float32), persistent=False)
        self.register_buffer("tok_force", torch.zeros(size, dtype=torch.int64), persistent=False)
        for name, fill in (("tok_read_idx", READ_ZERO), ("tok_cur_idx", DUMP), ("tok_next_idx", DUMP)):
            self.register_buffer(name, torch.full((size,), fill, dtype=torch.int64), persistent=False)
        self.register_buffer("tok_w", torch.zeros(n_depths, hidden, dtype=torch.float32), persistent=False)
        self.register_buffer("tok_b", torch.zeros(n_depths, dtype=torch.float32), persistent=False)
        # behavior policy mu = (1 - mix) * pi + mix * onehot(mix_depth) (importance-sampled warm start)
        self.register_buffer("tok_mix", torch.zeros(n_depths, dtype=torch.float32), persistent=False)
        self.register_buffer("tok_mix_w", torch.zeros(1, dtype=torch.float32), persistent=False)
        # two extra elements: READ_ZERO (never written, reads as "no decision") and DUMP (sink for writes)
        self.register_buffer("tok_rec", torch.zeros(MAX_SLOTS * MAX_GEN + 2, dtype=torch.int8), persistent=False)
        if _HEAD:
            self.tok_w.copy_(_HEAD["W"]); self.tok_b.copy_(_HEAD["b"])
            self.tok_mix.copy_(_HEAD["mix"]); self.tok_mix_w.copy_(_HEAD["mix_w"])
        _MODELS.append(self)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        n = hidden_states.shape[0]
        K = self.total_ut_steps
        read = self.tok_rec[self.tok_read_idx[:n]].long()
        force = self.tok_force[:n]
        depth = torch.where(force > 0, force, torch.where(read > 0, read, torch.full_like(read, K)))
        exited = torch.zeros(n, dtype=torch.bool, device=hidden_states.device)
        carry = [None] * len(self.layers)
        output = None
        for t in range(K):
            done = exited.unsqueeze(-1)  # exited after a loop < t+1: K/V frozen at the exit loop
            residual = None
            for j, layer in enumerate(self.layers[self.start_layer : self.end_layer]):
                hidden_states, residual, carry[j] = _layer_forward(layer, positions, hidden_states, t, residual,
                                                                   done, None if SELECT else carry[j])
            hidden_states, _ = self.norm(hidden_states, residual)
            # clone: the next loop's fused add-RMSNorm updates this tensor in place
            output = hidden_states.clone() if output is None else torch.where(done, output, hidden_states)
            exited = exited | (depth == t + 1)
        # record the depth this position ran at, then sample the next position's depth from its output state
        cur_idx, next_idx = self.tok_cur_idx[:n], self.tok_next_idx[:n]
        cur = self.tok_rec[cur_idx]
        self.tok_rec.index_put_((cur_idx,), torch.where(cur == 0, depth.to(torch.int8), cur))
        p = torch.softmax(output.float() @ self.tok_w.t() + self.tok_b, dim=-1)
        p = (1.0 - self.tok_mix_w) * p + self.tok_mix_w * self.tok_mix  # behavior policy mu
        k_next = (1 + sample_from_probs(p, self.tok_u[:n])).to(torch.int8)
        nxt = self.tok_rec[next_idx]
        self.tok_rec.index_put_((next_idx,), torch.where(nxt == 0, k_next, nxt))
        return output

    model_cls.__init__ = __init__
    model_cls.forward = forward
    model_cls._token_depth_patched = True

    runner_cls = gpu_model_runner.GPUModelRunner
    orig_prepare = runner_cls._prepare_inputs

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens_np, *args, **kwargs):
        result = orig_prepare(self, scheduler_output, num_scheduled_tokens_np, *args, **kwargs)
        if not _MODELS:
            return result
        n_req = self.input_batch.num_reqs
        on, slot, seed, force, sc_d, sc_f = [], [], [], [], [], []
        for req_id in self.input_batch.req_ids[:n_req]:
            sp = self.requests[req_id].sampling_params
            extra = (sp.extra_args or {}) if sp is not None else {}
            on.append(bool(extra.get("tok_policy", False)))
            slot.append(int(extra.get("tok_slot", -1)))
            seed.append(int(extra.get("tok_seed", 0)))
            force.append(int(extra.get("tok_force", 0)))
            sc = extra.get("tok_scatter") or (0, 0.0)
            sc_d.append(int(sc[0])); sc_f.append(float(sc[1]))
        total = int(num_scheduled_tokens_np[:n_req].sum())
        req_idx = np.repeat(np.arange(n_req), num_scheduled_tokens_np[:n_req])
        pos = (self.positions.np[:total] if hasattr(self.positions, "np") else self.positions_np[:total]).astype(np.int64)
        gen = pos - (self.input_batch.num_prompt_tokens[:n_req][req_idx].astype(np.int64) - 1)  # generated index
        slot_t = np.asarray(slot, dtype=np.int64)[req_idx]
        force_t = np.asarray(force, dtype=np.int64)[req_idx]
        if any(sc_f):  # tests: a random fraction of generated positions (g >= 1) at the scatter depth
            u_sc = uniforms(np.asarray(seed, dtype=np.int64)[req_idx] + 7_777_777, pos)
            hit = (gen >= 1) & (force_t > 0) & (u_sc < np.asarray(sc_f, dtype=np.float32)[req_idx])
            force_t = np.where(hit, np.asarray(sc_d, dtype=np.int64)[req_idx], force_t)
        on_t = np.asarray(on, dtype=bool)[req_idx]
        ok = (slot_t >= 0) & (slot_t < MAX_SLOTS)
        base = slot_t * MAX_GEN
        read_idx = np.where(ok & on_t & (gen >= 1) & (gen < MAX_GEN), base + gen, READ_ZERO)
        cur_idx = np.where(ok & (on_t | (force_t > 0)) & (gen >= 0) & (gen < MAX_GEN), base + gen, DUMP)
        next_idx = np.where(ok & on_t & (gen >= 0) & (gen + 1 < MAX_GEN), base + gen + 1, DUMP)
        u = uniforms(np.asarray(seed, dtype=np.int64)[req_idx], pos + 1)  # u of the position being decided
        for m in _MODELS:
            m.tok_force.zero_(); m.tok_read_idx.fill_(READ_ZERO)
            m.tok_cur_idx.fill_(DUMP); m.tok_next_idx.fill_(DUMP)
            if total:
                m.tok_force[:total].copy_(torch.from_numpy(force_t))
                m.tok_read_idx[:total].copy_(torch.from_numpy(read_idx))
                m.tok_cur_idx[:total].copy_(torch.from_numpy(cur_idx))
                m.tok_next_idx[:total].copy_(torch.from_numpy(next_idx))
                m.tok_u[:total].copy_(torch.from_numpy(u))
        return result

    runner_cls._prepare_inputs = _prepare_inputs


def behavior_mix(n_depths, mix_w, mix_depth):
    """(mix vector, weight): mu = (1 - w) * pi + w * onehot(mix_depth); w = 0 -> mu = pi."""
    v = torch.zeros(n_depths, dtype=torch.float32)
    if mix_depth:
        v[int(mix_depth) - 1] = 1.0
    return v, torch.tensor([float(mix_w) if mix_depth else 0.0], dtype=torch.float32)


def set_head(W, b, mix_w=0.0, mix_depth=0):
    """Head weights (n_depths, H) and bias (n_depths,) for every live model in this process (and later ones);
    rollouts sample from mu = (1 - mix_w) * pi + mix_w * onehot(mix_depth)."""
    _HEAD["W"] = torch.as_tensor(W, dtype=torch.float32).cpu()
    _HEAD["b"] = torch.as_tensor(b, dtype=torch.float32).cpu()
    _HEAD["mix"], _HEAD["mix_w"] = behavior_mix(_HEAD["W"].shape[0], mix_w, mix_depth)
    for m in _MODELS:
        m.tok_w.copy_(_HEAD["W"]); m.tok_b.copy_(_HEAD["b"])
        m.tok_mix.copy_(_HEAD["mix"]); m.tok_mix_w.copy_(_HEAD["mix_w"])


def clear_records():
    for m in _MODELS:
        m.tok_rec.zero_()


def read_records(slots, lengths):
    """Per-token depths of the first lengths[i] generated tokens of slots[i] (one model per process)."""
    m = _MODELS[0]
    rec = m.tok_rec[: MAX_SLOTS * MAX_GEN].view(MAX_SLOTS, MAX_GEN)
    rows = rec[torch.as_tensor(list(slots), device=rec.device)].cpu().numpy()
    return [rows[i, :int(n)].astype(np.int64) for i, n in enumerate(lengths)]


def patch_verl_rollout():
    import contextlib  # noqa: F401
    from verl.workers.rollout.vllm_rollout import vllm_rollout_spmd

    rollout_cls = vllm_rollout_spmd.vLLMRollout
    if getattr(rollout_cls, "_token_depth_patched", False):
        return
    orig_generate_sequences = rollout_cls.generate_sequences

    def generate_sequences(self, prompts, **kwargs):
        head = prompts.meta_info.get("tok_head")
        if head is None:  # validation / no policy: all loops
            return orig_generate_sequences(self, prompts, **kwargs)
        set_head(head["W"], head["b"], head.get("mix_w", 0.0), head.get("mix_depth", 0))
        batch_size = len(prompts)
        if batch_size > MAX_SLOTS:
            raise ValueError(f"{batch_size} samples on one rollout worker > MAX_SLOTS={MAX_SLOTS}")
        seeds = prompts.batch["tok_seed"].detach().cpu().long().tolist()
        engine = self.inference_engine
        orig_engine_generate = engine.generate

        def generate(*args, prompts=None, sampling_params=None, **gen_kwargs):
            if len(prompts) != batch_size:
                raise ValueError(f"expected {batch_size} vLLM inputs, got {len(prompts)}")
            sps = []
            for i in range(batch_size):
                sp = sampling_params.clone()
                sp.extra_args = {**(sp.extra_args or {}), "tok_policy": True, "tok_slot": i,
                                 "tok_seed": int(seeds[i])}
                sps.append(sp)
            return orig_engine_generate(*args, prompts=prompts, sampling_params=sps, **gen_kwargs)

        clear_records()
        engine.generate = generate
        try:
            output = orig_generate_sequences(self, prompts, **kwargs)
        finally:
            del engine.generate
        resp = output.batch["responses"]
        width = resp.shape[1]
        attn = output.batch["attention_mask"][:, -width:]
        lengths = attn.sum(-1).cpu().tolist()
        depth_tok = torch.zeros(batch_size, width, dtype=torch.int8)
        for i, row in enumerate(read_records(range(batch_size), lengths)):
            depth_tok[i, :len(row)] = torch.from_numpy(row.astype(np.int8))
        output.batch["ut_depth_tok"] = depth_tok.to(resp.device)
        output.batch["tok_seed"] = prompts.batch["tok_seed"].to(resp.device)
        return output

    rollout_cls.generate_sequences = generate_sequences
    rollout_cls._token_depth_patched = True


# ----------------------------------------------------------------------------------------------
# HF (verl actor / reference): the same per-token real exit, teacher-forced at the recorded depths
# ----------------------------------------------------------------------------------------------
# set_token_exit(depth) makes the next OuroModel forwards run with per-token depths (shape of input_ids, 1..K):
# loops t > d replace the token's K/V by its loop-d K/V in every layer (as vLLM's carried caches), and
# OuroForCausalLM picks each token's loop-d output (its ut_depth path). The patched layers return
# (hidden, k, v) so the carried K/V stay inside autograd and gradient checkpointing.
_TOKEN_EXIT = {"depth": None}


def set_token_exit(depth):
    _TOKEN_EXIT["depth"] = depth


def _hf_ouro_modules():
    return [m for name, m in list(sys.modules.items())
            if name.endswith("modeling_ouro") and hasattr(m, "OuroModel")]


@contextlib.contextmanager
def token_exit(depth):
    """depth: per-token depths with the shape of input_ids ((1, total_nnz) packed or (B, S))."""
    mods = _hf_ouro_modules()
    if not mods:
        raise RuntimeError("modeling_ouro is not loaded")
    for m in mods:
        patch_hf_ouro(m)
        m.set_ut_depth_override(depth)
    set_token_exit(depth)
    try:
        yield
    finally:
        set_token_exit(None)
        for m in mods:
            m.set_ut_depth_override(None)


def patch_hf_ouro(mod):
    """Real exit in a loaded modeling_ouro module (no-op when no depth is set)."""
    if getattr(mod, "_token_exit_patched", False):
        return
    import torch.nn.functional as F  # noqa: F401
    Attn, Layer, Model = mod.OuroAttention, mod.OuroDecoderLayer, mod.OuroModel
    orig_attn, orig_layer, orig_model = Attn.forward, Layer.forward, Model.forward

    def attn_forward(self, hidden_states, position_embeddings, attention_mask, past_key_value=None,
                     cache_position=None, current_ut=0, tok_exit=None, **kwargs):
        if tok_exit is None:
            return orig_attn(self, hidden_states, position_embeddings, attention_mask,
                             past_key_value=past_key_value, cache_position=cache_position,
                             current_ut=current_ut, **kwargs)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = mod.apply_rotary_pos_emb(q, k, cos, sin)
        frozen, ck, cv = tok_exit
        if frozen is not None:
            m = frozen.view(frozen.shape[0], 1, frozen.shape[1], 1)
            k = torch.where(m, ck, k)
            v = torch.where(m, cv, v)
        interface = mod.eager_attention_forward
        if self.config._attn_implementation != "eager":
            interface = mod.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        o, _ = interface(self, q, k, v, attention_mask, dropout=0.0 if not self.training else self.attention_dropout,
                         scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
        o = self.o_proj(o.reshape(*input_shape, -1).contiguous())
        return o, (k, v)

    def layer_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                      use_cache=False, cache_position=None, position_embeddings=None, tok_exit=None, **kwargs):
        if tok_exit is None:
            return orig_layer(self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                              past_key_value=past_key_value, use_cache=use_cache, cache_position=cache_position,
                              position_embeddings=position_embeddings, **kwargs)
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, (k, v) = self.self_attn(hidden_states=h, attention_mask=attention_mask, position_ids=position_ids,
                                   position_embeddings=position_embeddings, tok_exit=tok_exit, **kwargs)
        h = residual + self.input_layernorm_2(h)
        residual = h
        h = self.post_attention_layernorm_2(self.mlp(self.post_attention_layernorm(h)))
        return residual + h, k, v

    def model_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                      inputs_embeds=None, use_cache=None, cache_position=None, **kwargs):
        depth = _TOKEN_EXIT["depth"]
        if depth is None:
            return orig_model(self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                              past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
                              cache_position=cache_position, **kwargs)
        if past_key_values is not None or use_cache:
            raise ValueError("token exit is teacher-forced only (no KV cache)")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        mask_kwargs = {"config": self.config, "input_embeds": inputs_embeds, "attention_mask": attention_mask,
                       "cache_position": cache_position, "past_key_values": None, "position_ids": position_ids}
        masks = {"full_attention": mod.create_causal_mask(**mask_kwargs)}
        if self.has_sliding_layers:
            masks["sliding_attention"] = mod.create_sliding_window_causal_mask(**mask_kwargs)
        depth = depth.to(inputs_embeds.device).long()
        if depth.shape != inputs_embeds.shape[:2]:
            raise ValueError(f"token exit depth {tuple(depth.shape)} vs input {tuple(inputs_embeds.shape[:2])}")
        h = inputs_embeds
        pe = self.rotary_emb(h, position_ids)
        exited = torch.zeros_like(depth, dtype=torch.bool)
        layers = self.layers[: self.config.num_hidden_layers]
        carry = [(None, None)] * len(layers)
        hs_list, gate_list = [], []
        for t in range(self.total_ut_steps):
            frozen = exited.clone() if t > 0 else None
            for j, layer in enumerate(layers):
                ck, cv = carry[j]
                h, k, v = layer(h, attention_mask=masks[layer.attention_type], position_ids=position_ids,
                                cache_position=cache_position, position_embeddings=pe, current_ut=t,
                                tok_exit=(frozen, ck, cv), **kwargs)
                carry[j] = (k, v)
            h = self.norm(h)
            hs_list.append(h)
            gate_list.append(self.early_exit_gate(h))
            exited = exited | (depth == t + 1)
        return (mod.BaseModelOutputWithPast(last_hidden_state=h, past_key_values=None), hs_list, gate_list)

    Attn.forward, Layer.forward, Model.forward = attn_forward, layer_forward, model_forward
    mod._token_exit_patched = True


def full_depth(input_ids, attention_mask, responses, depth_tok, K):
    """Per-position depths (B, S) of a verl batch (left-padded prompt | right-padded response): the forward at
    the last prompt position produces response token 0, so position prompt_width - 1 + g runs depth_tok[g]
    (recorded, token 0 = K); every other position (prompt, last response token, padding) runs K."""
    B, S = input_ids.shape
    R = responses.shape[1]
    d = torch.full((B, S), K, dtype=torch.long, device=input_ids.device)
    rec = depth_tok.to(input_ids.device).long()
    rec = torch.where(rec > 0, rec, torch.full_like(rec, K))
    d[:, S - R - 1: S - 1] = rec
    return d


def patch_verl_actor():
    """verl actor / ref forwards on batches with ut_depth_tok run at the recorded per-token depths."""
    from verl import DataProto
    from verl.workers.actor import dp_actor

    if getattr(dp_actor.DataParallelPPOActor, "_token_exit_patched", False):
        return
    orig_select = DataProto.select

    def select(self, batch_keys=None, non_tensor_batch_keys=None, meta_info_keys=None, deepcopy=False):
        if batch_keys is not None and self.batch is not None:
            extra = [k for k in ("ut_depth_tok",) if k in self.batch.keys() and k not in batch_keys]
            if extra:
                batch_keys = list(batch_keys) + extra
        return orig_select(self, batch_keys, non_tensor_batch_keys, meta_info_keys, deepcopy)

    DataProto.select = select
    orig_forward = dp_actor.DataParallelPPOActor._forward_micro_batch

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False):
        if "ut_depth_tok" not in micro_batch.keys():
            return orig_forward(self, micro_batch, temperature, calculate_entropy)
        am = micro_batch["attention_mask"]
        K = _model_loops(self.actor_module)
        d = full_depth(micro_batch["input_ids"], am, micro_batch["responses"], micro_batch["ut_depth_tok"], K)
        if self.use_remove_padding:
            if getattr(self, "ulysses_sequence_parallel_size", 1) != 1:
                raise NotImplementedError("token exit with Ulysses sequence parallelism")
            _, indices, *_ = dp_actor.unpad_input(am.unsqueeze(-1), am)
            d = d.reshape(-1)[indices].unsqueeze(0)
        with token_exit(d):
            return orig_forward(self, micro_batch, temperature, calculate_entropy)

    dp_actor.DataParallelPPOActor._forward_micro_batch = _forward_micro_batch
    dp_actor.DataParallelPPOActor._token_exit_patched = True


def _model_loops(module):
    for m in module.modules():
        if type(m).__name__ == "OuroModel":
            return int(m.total_ut_steps)
    raise RuntimeError("no OuroModel")


def apply():
    """Worker-side patches (call in the verl worker process before the rollout engine exists)."""
    patch_vllm()
    patch_verl_rollout()
    patch_verl_actor()
