"""Depth policy as a fine-tuned model: a copy of Ouro run at a fixed (small) number of loops, plus a linear
layer on the last prompt token, trained with REINFORCE while the generator stays frozen.

    pi_theta(k | x) = softmax(W h_theta(x) + b),   h_theta(x) = Ouro's final-norm hidden state of the last
                                                   prompt token after `loops` loops (2048-d)

All parameters (backbone, W, b) are trained with one AdamW learning rate. W and b start at zero, so the
policy starts uniform over depths. Same interface as depth_policy.DepthPolicy (sample_depths, greedy_depths,
update, last_sample_prob, depths), so the GRPO driver uses either; it lives in the driver process on one GPU
(next to that GPU's vLLM engine) and reads the exact prompt the generator sees.

Update (one step per training step, pooled per problem):
    L = -(1/N) sum_i A_i log pi(k_i | x_i) - beta * mean_x H(pi(.|x)),
with A_i the rollout's advantage (reward minus the mean reward of its problem's rollouts).
"""

import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


class DepthPolicyModel:
    def __init__(self, model_path, depths=(1, 2, 3, 4), loops=1, lr=1e-5, entropy_coef=0.01, seed=0,
                 device="cuda:0", grad_clip=1.0, warmup_steps=10, betas=(0.9, 0.95), weight_decay=0.0,
                 micro_batch=8, micro_tokens=4096, grad_checkpointing=True, init_std=0.02):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from math_utils.prompting import format_math_prompt

        self.depths = [int(k) for k in depths]
        self.entropy_coef, self.grad_clip, self.warmup_steps, self.lr = entropy_coef, grad_clip, warmup_steps, lr
        # Activation memory of update() is bounded by micro-batches of at most `micro_batch` prompts and
        # `micro_tokens` padded tokens (prompts sorted by length), plus gradient checkpointing in the backbone:
        # this GPU is shared with a vLLM engine, and fixed-size micro-batches ran out of memory on long prompts.
        self.micro_batch, self.micro_tokens = micro_batch, micro_tokens
        self.device = torch.device(device)
        self._format = format_math_prompt
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        lm = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.float32,
                                                  total_ut_steps=loops)
        assert lm.config.total_ut_steps == loops, lm.config.total_ut_steps
        self.loops = loops
        self.backbone = lm.model.to(self.device)  # transformer without the vocabulary head
        del lm
        if grad_checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.manual_seed(seed)
        self.out = torch.nn.Linear(self.backbone.config.hidden_size, len(self.depths)).to(self.device)
        # Random W (N(0, init_std^2), the Hugging Face convention for classification heads) so the backbone gets
        # gradient from the first step; init_std=0 gives the old all-zero (exactly uniform) start. Bias starts at 0.
        if init_std > 0:
            torch.nn.init.normal_(self.out.weight, std=init_std)
        else:
            torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)
        self.params = list(self.backbone.parameters()) + list(self.out.parameters())
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=betas, weight_decay=weight_decay)
        self.updates = 0
        self.rng = np.random.default_rng(seed)
        self.features = {}  # interface parity with DepthPolicy (no precomputed features)

    # ------------------------------------------------------------------ forward
    def _tokenize(self, problems):
        texts = [self._format(p, self.tokenizer, use_few_shot=False) for p in problems]
        ids = [self.tokenizer(t, add_special_tokens=False).input_ids for t in texts]
        width = max(map(len, ids))
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        # Right padding: with causal attention the last real token never sees the padding after it.
        batch = torch.full((len(ids), width), pad, dtype=torch.long)
        for i, t in enumerate(ids):
            batch[i, :len(t)] = torch.tensor(t)
        last = torch.tensor([len(t) - 1 for t in ids])
        return batch.to(self.device), last.to(self.device)

    def logprobs(self, problems):
        """(B, len(depths)) log pi(k | x), with gradients."""
        ids, last = self._tokenize(problems)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, hidden_list, _ = self.backbone(input_ids=ids, use_cache=False)
            h = hidden_list[-1][torch.arange(len(ids), device=self.device), last]  # final-norm state, last loop
        return torch.log_softmax(self.out(h.float()), dim=-1)

    def _chunks(self, problems):
        """Index lists of micro-batches: prompts sorted by length, at most micro_batch prompts and micro_tokens
        padded tokens each."""
        lens = [len(self.tokenizer(self._format(p, self.tokenizer, use_few_shot=False),
                                   add_special_tokens=False).input_ids) for p in problems]
        order = sorted(range(len(problems)), key=lambda i: lens[i])
        chunks, cur = [], []
        for i in order:
            if cur and (len(cur) + 1 > self.micro_batch or (len(cur) + 1) * max(lens[j] for j in cur + [i]) > self.micro_tokens):
                chunks.append(cur); cur = []
            cur.append(i)
        if cur:
            chunks.append(cur)
        return chunks

    def probs(self, problems):
        self.backbone.eval()
        out = torch.zeros(len(problems), len(self.depths))
        with torch.no_grad():
            for idx in self._chunks(problems):
                out[idx] = self.logprobs([problems[i] for i in idx]).exp().cpu()
        return out

    # ------------------------------------------------------------------ acting
    def sample_depths(self, problems, n):
        """Depths for the n interleaved rollouts of each prompt: int32 tensor of length len(problems) * n."""
        q = self.probs(problems).numpy().astype(np.float64)
        q /= q.sum(1, keepdims=True)
        idx = np.stack([self.rng.choice(len(self.depths), size=n, p=row) for row in q])
        return torch.tensor(np.asarray(self.depths)[idx].reshape(-1), dtype=torch.int32)

    def greedy_depths(self, problems):
        q = self.probs(problems)
        return torch.tensor(np.asarray(self.depths)[q.argmax(1).numpy()], dtype=torch.int32)

    # ------------------------------------------------------------------ learning
    def update(self, problems, depths, advantages, steps=1):
        """REINFORCE step. problems: one entry per rollout (the repeated batch); depths, advantages: (N,).
        Rollouts of the same problem are pooled: sum_i A_i grad log pi(k_i|x) = sum_k (sum_{i: k_i=k} A_i)
        grad log pi(k|x), so the backbone runs once per distinct problem."""
        adv = torch.as_tensor(np.asarray(advantages, dtype=np.float32))
        n_total = len(problems)
        uniq, inverse = {}, []
        for p in problems:
            inverse.append(uniq.setdefault(p, len(uniq)))
        uniq_problems = list(uniq)
        a_idx = torch.tensor([self.depths.index(int(k)) for k in depths])
        inverse = torch.tensor(inverse)
        coef = torch.zeros(len(uniq_problems), len(self.depths))
        coef.index_put_((inverse, a_idx), adv, accumulate=True)  # sum of advantages per (problem, depth)
        coef = coef.to(self.device) / n_total

        q_before = self.probs(uniq_problems)
        self.last_sample_prob = q_before[inverse, a_idx].numpy()
        self.backbone.train()
        for _ in range(steps):
            self.updates += 1
            for g in self.opt.param_groups:
                g["lr"] = self.lr * min(1.0, self.updates / max(1, self.warmup_steps))
            # Gradient accumulation over micro-batches of prompts; the summed loss equals the full-batch loss.
            self.opt.zero_grad(set_to_none=True)
            loss_sum, ent_sum, n_u = 0.0, 0.0, len(uniq_problems)
            torch.cuda.reset_peak_memory_stats(self.device)
            for idx in self._chunks(uniq_problems):
                logp = self.logprobs([uniq_problems[i] for i in idx])
                ent = -(logp.exp() * logp).sum(1)
                part = -(coef[idx] * logp).sum() - self.entropy_coef * ent.sum() / n_u
                part.backward()
                loss_sum += part.item()
                ent_sum += ent.sum().item()
            loss, entropy = torch.tensor(loss_sum), torch.tensor(ent_sum / n_u)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip).item()
            self.opt.step()
        q = self.probs(uniq_problems)
        torch.cuda.empty_cache()  # give the freed activation memory back: this GPU is shared with a vLLM engine
        metrics = {"depth_policy/loss": loss.item(), "depth_policy/entropy": entropy.item(),
                   "depth_policy/grad_norm": grad_norm, "depth_policy/lr": self.opt.param_groups[0]["lr"],
                   "depth_policy/adv_abs_mean": float(adv.abs().mean()),
                   "depth_policy/out_weight_norm": self.out.weight.norm().item(),
                   "depth_policy/out_bias_absmax": self.out.bias.abs().max().item(),
                   "depth_policy/gpu_peak_gib": torch.cuda.max_memory_allocated(self.device) / 2**30}
        for j, k in enumerate(self.depths):
            metrics[f"depth_policy/q_k{k}"] = float(q[:, j].mean())
            mask = a_idx == j
            metrics[f"depth_policy/sampled_k{k}"] = float(mask.float().mean())
            if mask.any():
                metrics[f"depth_policy/adv_k{k}"] = float(adv[mask].mean())
        return metrics

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self, with_optimizer=False):
        """Weights in bf16 (about 2.8 GB); with_optimizer adds the fp32 weights and AdamW state for resuming."""
        state = {"kind": "model", "depths": self.depths, "loops": self.loops, "updates": self.updates,
                 "rng": self.rng.bit_generator.state,
                 "out": {k: v.detach().cpu() for k, v in self.out.state_dict().items()}}
        if with_optimizer:
            state["backbone"] = {k: v.detach().cpu() for k, v in self.backbone.state_dict().items()}
            state["opt"] = self.opt.state_dict()
        else:
            state["backbone"] = {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.backbone.state_dict().items()}
        return state

    def load_state_dict(self, state):
        if state.get("kind") != "model":
            raise ValueError("not a depth-policy-model checkpoint")
        if list(state["depths"]) != self.depths or int(state["loops"]) != self.loops:
            raise ValueError(f"checkpoint depths/loops {state['depths']}/{state['loops']} != {self.depths}/{self.loops}")
        self.backbone.load_state_dict({k: v.float() for k, v in state["backbone"].items()})
        self.out.load_state_dict(state["out"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])
        self.updates = int(state["updates"])
        self.rng.bit_generator.state = state["rng"]

    def save_checkpoint(self, directory, step):
        """step_<N>.pt: weights only; latest.pt: everything needed to resume."""
        os.makedirs(directory, exist_ok=True)
        torch.save({"policy": self.state_dict(), "global_steps": step}, os.path.join(directory, f"step_{step}.pt"))
        torch.save({"policy": self.state_dict(with_optimizer=True), "global_steps": step},
                   os.path.join(directory, "latest.pt"))
