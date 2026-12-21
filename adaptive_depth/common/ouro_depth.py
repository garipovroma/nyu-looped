"""Per-sample recurrent depth for Ouro in vLLM rollouts and verl training.

Ouro runs a shared layer stack for `total_ut_steps` loops. Loop l of a token depends only on loops
<= l (of that token and earlier tokens), so running K loops and reading the output after loop k is
exactly the same as running k loops, including the KV cache for loops 1..k. That turns "a
different depth per sample" into a selection problem: every token runs all K loops and its output
(hidden state -> logits) is taken from loop k of its sample. Rollouts and log-probs therefore cost
K loops per token whatever k is; reported compute should use the nominal k.

Pieces (all opt-in via apply(), which the verl worker calls when OURO_UT_DEPTH_SCHEDULE is set):

  patch_vllm()          vLLM's OuroModel keeps a per-token int buffer `ut_depth` and picks each
                        token's output from its loop; GPUModelRunner._prepare_inputs fills the
                        buffer from each request's SamplingParams.extra_args["ut_depth"]
                        (0 or missing = all loops). The buffer is a fixed GPU tensor, so CUDA
                        graphs stay valid. Requires the engine in this process (verl's
                        external_launcher does this; for a plain LLM set
                        VLLM_ENABLE_V1_MULTIPROCESSING=0).
  patch_verl_rollout()  vLLMRollout.generate_sequences assigns each sample a depth from the
                        schedule (by its index among the n rollouts of its prompt), passes it to
                        vLLM, and returns it in the batch as `ut_depth`.
  patch_verl_actor()    keeps `ut_depth` in the actor/ref micro-batches and hands the HF model a
                        per-token depth (packed like input_ids when padding is removed).
                        The HF side lives in modeling_ouro.py (`ut_depth` / `set_ut_depth_override`).

Depths are 1-based loop counts (k = 2 means "output after the 2nd loop").
"""

import contextlib
import os
import sys

import numpy as np
import torch

ENV_SCHEDULE = "OURO_UT_DEPTH_SCHEDULE"  # e.g. "2,3,4"


def depth_schedule():
    """Depths to cycle through for the n rollouts of each prompt, or None when disabled."""
    value = os.environ.get(ENV_SCHEDULE, "").strip()
    return [int(x) for x in value.split(",") if x.strip()] if value else None


def assign_depths(batch_size: int, n: int, schedule):
    """Rollout i gets schedule[(i % n) % len(schedule)]: samples of one prompt are contiguous
    (verl repeats with interleave=True), so each prompt's group covers the schedule the same way."""
    return torch.tensor([schedule[(i % n) % len(schedule)] for i in range(batch_size)], dtype=torch.int32)


# ----------------------------------------------------------------------------------------------
# vLLM
# ----------------------------------------------------------------------------------------------

_VLLM_DEPTH_BUFFERS = []  # ut_depth buffers of live vLLM Ouro models in this process


def patch_vllm():
    from vllm.model_executor.models import ouro as vllm_ouro
    from vllm.v1.worker import gpu_model_runner

    model_cls = vllm_ouro.OuroModel
    if getattr(model_cls, "_ut_depth_patched", False):
        return

    orig_init = model_cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        vllm_config = kwargs.get("vllm_config", args[0] if args else None)
        size = vllm_config.scheduler_config.max_num_batched_tokens + 1024
        self.register_buffer("ut_depth", torch.zeros(size, dtype=torch.int32), persistent=False)
        _VLLM_DEPTH_BUFFERS.append(self.ut_depth)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        depth = self.ut_depth[: hidden_states.shape[0]].unsqueeze(-1)
        output = None
        for current_ut in range(self.total_ut_steps):
            residual = None
            for layer in self.layers[self.start_layer : self.end_layer]:
                hidden_states, residual = layer(positions, hidden_states, current_ut, residual)
            hidden_states, _ = self.norm(hidden_states, residual)
            if output is None:
                output = hidden_states
            elif current_ut == self.total_ut_steps - 1:
                # 0 (default) and out-of-range depths mean "all loops".
                output = torch.where((depth >= current_ut + 1) | (depth <= 0), hidden_states, output)
            else:
                output = torch.where(depth == current_ut + 1, hidden_states, output)
        return output

    model_cls.__init__ = __init__
    model_cls.forward = forward
    model_cls._ut_depth_patched = True

    runner_cls = gpu_model_runner.GPUModelRunner
    orig_prepare = runner_cls._prepare_inputs

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens_np, *args, **kwargs):
        result = orig_prepare(self, scheduler_output, num_scheduled_tokens_np, *args, **kwargs)
        if _VLLM_DEPTH_BUFFERS:
            depths = []
            for req_id in self.input_batch.req_ids:
                sp = self.requests[req_id].sampling_params
                depths.append(int(((sp.extra_args or {}) if sp is not None else {}).get("ut_depth", 0)))
            per_token = torch.from_numpy(np.repeat(np.asarray(depths, dtype=np.int32), num_scheduled_tokens_np))
            for buf in _VLLM_DEPTH_BUFFERS:
                buf.zero_()
                buf[: per_token.numel()].copy_(per_token)
        return result

    runner_cls._prepare_inputs = _prepare_inputs


def sampling_params_with_depths(sampling_params, depths):
    """One SamplingParams per request carrying its depth in extra_args."""
    out = []
    for d in depths:
        sp = sampling_params.clone()
        sp.extra_args = {**(sp.extra_args or {}), "ut_depth": int(d)}
        out.append(sp)
    return out


# ----------------------------------------------------------------------------------------------
# verl rollout
# ----------------------------------------------------------------------------------------------

def patch_verl_rollout():
    from verl.workers.rollout.vllm_rollout import vllm_rollout_spmd

    rollout_cls = vllm_rollout_spmd.vLLMRollout
    if getattr(rollout_cls, "_ut_depth_patched", False):
        return
    orig_generate_sequences = rollout_cls.generate_sequences

    def generate_sequences(self, prompts, **kwargs):
        schedule = depth_schedule()
        if not schedule or prompts.meta_info.get("validate", False):
            return orig_generate_sequences(self, prompts, **kwargs)
        batch_size, n = len(prompts), int(self.config.n)
        if prompts.batch is not None and "ut_depth" in prompts.batch.keys():
            # Depths chosen by the driver (the depth policy, adaptive_depth/common/depth_policy.py).
            depths = prompts.batch["ut_depth"].detach().cpu().to(torch.int32)
        else:
            if batch_size % n:
                raise ValueError(f"rollout chunk of {batch_size} samples is not a multiple of n={n}")
            depths = assign_depths(batch_size, n, schedule)
        engine = self.inference_engine
        orig_engine_generate = engine.generate

        def generate(*args, prompts=None, sampling_params=None, **gen_kwargs):
            if len(prompts) != batch_size:
                raise ValueError(f"expected {batch_size} vLLM inputs, got {len(prompts)}")
            return orig_engine_generate(*args, prompts=prompts,
                                        sampling_params=sampling_params_with_depths(sampling_params, depths.tolist()),
                                        **gen_kwargs)

        engine.generate = generate
        try:
            output = orig_generate_sequences(self, prompts, **kwargs)
        finally:
            del engine.generate  # back to the class method
        output.batch["ut_depth"] = depths.to(output.batch["responses"].device)
        return output

    rollout_cls.generate_sequences = generate_sequences
    rollout_cls._ut_depth_patched = True


# ----------------------------------------------------------------------------------------------
# verl actor / reference log-probs and updates
# ----------------------------------------------------------------------------------------------

def _ouro_hf_modules():
    """The dynamically loaded modeling_ouro modules (trust_remote_code) in this process."""
    return [m for name, m in list(sys.modules.items())
            if name.endswith("modeling_ouro") and hasattr(m, "set_ut_depth_override")]


@contextlib.contextmanager
def ut_depth_override(per_token_depth):
    mods = _ouro_hf_modules()
    if not mods:
        raise RuntimeError("modeling_ouro with ut_depth support is not loaded")
    for m in mods:
        m.set_ut_depth_override(per_token_depth)
    try:
        yield
    finally:
        for m in mods:
            m.set_ut_depth_override(None)


def patch_verl_actor():
    from verl import DataProto
    from verl.workers.actor import dp_actor

    if getattr(dp_actor.DataParallelPPOActor, "_ut_depth_patched", False):
        return

    # compute_log_prob / update_policy select a fixed list of batch keys; keep ut_depth along.
    orig_select = DataProto.select

    def select(self, batch_keys=None, non_tensor_batch_keys=None, meta_info_keys=None, deepcopy=False):
        if (batch_keys is not None and self.batch is not None and "ut_depth" in self.batch.keys()
                and "ut_depth" not in batch_keys):
            batch_keys = list(batch_keys) + ["ut_depth"]
        return orig_select(self, batch_keys, non_tensor_batch_keys, meta_info_keys, deepcopy)

    DataProto.select = select

    orig_forward = dp_actor.DataParallelPPOActor._forward_micro_batch

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False):
        if "ut_depth" not in micro_batch.keys():
            return orig_forward(self, micro_batch, temperature, calculate_entropy)
        attention_mask = micro_batch["attention_mask"]
        per_token = micro_batch["ut_depth"].view(-1, 1).expand_as(attention_mask)
        if self.use_remove_padding:
            if getattr(self, "ulysses_sequence_parallel_size", 1) != 1:
                raise NotImplementedError("per-sample ut_depth with Ulysses sequence parallelism")
            _, indices, *_ = dp_actor.unpad_input(attention_mask.unsqueeze(-1), attention_mask)
            per_token = per_token.reshape(-1)[indices].unsqueeze(0)  # (1, total_nnz), like input_ids_rmpad
        with ut_depth_override(per_token):
            return orig_forward(self, micro_batch, temperature, calculate_entropy)

    dp_actor.DataParallelPPOActor._forward_micro_batch = _forward_micro_batch
    dp_actor.DataParallelPPOActor._ut_depth_patched = True


def apply():
    """All worker-side patches (call in the verl worker process before the rollout engine exists)."""
    patch_vllm()
    patch_verl_rollout()
    patch_verl_actor()


# ----------------------------------------------------------------------------------------------
# Driver side: per-depth training metrics
# ----------------------------------------------------------------------------------------------

def patch_verl_metrics():
    """Add depth/k{d}/score_mean, response_length_mean and frac per depth to verl's step metrics.
    Patched in metric_utils (where grpo_train's loop imports it at call time) and in ray_trainer
    (which binds it at import)."""
    from verl.trainer.ppo import metric_utils, ray_trainer

    if getattr(metric_utils, "_ut_depth_metrics_patched", False):
        return
    orig = metric_utils.compute_data_metrics

    def compute_data_metrics(batch, use_critic=True):
        metrics = orig(batch, use_critic=use_critic)
        if batch.batch is None or "ut_depth" not in batch.batch.keys():
            return metrics
        depth = batch.batch["ut_depth"].cpu()
        # Correctness before any compute penalty (depth_reward.py), else the reward score.
        score = (batch.batch["correct_score"] if "correct_score" in batch.batch.keys()
                 else batch.batch["token_level_scores"].sum(-1)).float().cpu()
        response_length = batch.batch["response_mask"].sum(-1).float().cpu() \
            if "response_mask" in batch.batch.keys() else None
        for d in sorted(set(depth.tolist())):
            m = depth == d
            metrics[f"depth/k{d}/score_mean"] = score[m].mean().item()
            metrics[f"depth/k{d}/frac"] = m.float().mean().item()
            if response_length is not None:
                metrics[f"depth/k{d}/response_length_mean"] = response_length[m].mean().item()
            if "compute_penalty" in batch.batch.keys():
                metrics[f"depth/k{d}/compute_penalty_mean"] = batch.batch["compute_penalty"].cpu()[m].float().mean().item()
        return metrics

    metric_utils.compute_data_metrics = compute_data_metrics
    ray_trainer.compute_data_metrics = compute_data_metrics
    metric_utils._ut_depth_metrics_patched = True
