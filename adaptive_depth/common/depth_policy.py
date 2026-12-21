"""Depth policy q(k | x) for GRPO training: picks the recurrent depth of every rollout.

A linear softmax head over the candidate depths (default 1..4) on a fixed prompt feature, Ouro's hidden
state of the last prompt token after loop 2 (adaptive_depth/probe/extract_features.py). It lives on the
verl driver (TimedRayPPOTrainer in grpo_experiments/grpo_train.py):

  1. before rollout: look up each prompt's feature, sample k ~ q(.|x) for each of its n rollouts and put
     the depths on the generation batch as "ut_depth" (the patched vLLM rollout runs each sample at its
     depth, adaptive_depth/common/ouro_depth.py);
  2. after the advantages: REINFORCE on the head,
        L = -mean_i A_i * log q(k_i | x_i) - beta * mean_x H(q(.|x)),
     with A_i the rollout's GRPO group advantage of R = correct - lambda * cost (depth_reward.py), so the
     baseline is the group mean over the prompt's rollouts at their sampled depths.

The features are precomputed with the base model and looked up by problem text; that is exact while the
LM is frozen (--freeze_lm). The head never backpropagates into the LM.

Two feature modes. Standardized (default): features centered and scaled over the problem set, so the mean
logit of every depth is zero and preferences shared by all prompts live in the head's bias. Raw
(raw_features=True): the hidden states as they are and a bias-free head, as in LLM classification heads;
the residual stream's component shared by all prompts (~58% of the loop-2 energy, cos >= 0.55 with every
prompt) then plays the role of the bias and learns at the weights' rate.
"""

import json
import os

import numpy as np
import torch


class DepthPolicy:
    def __init__(self, feature_files, problem_files, depths=(1, 2, 3, 4), lr=1e-4, entropy_coef=0.01,
                 seed=0, loop=2, bias_lr=None, raw_features=False):
        """feature_files: extract_features.py outputs (pid, last[n, loops, d], ...); problem_files: the JSONL
        datasets the features were computed from (unique_id, problem), to map problem text -> feature."""
        self.depths = [int(k) for k in depths]
        self.entropy_coef = float(entropy_coef)
        self.loop = int(loop)
        by_pid = {}
        for path in feature_files:
            f = np.load(path)
            for pid, vec in zip(f["pid"], f["last"][:, self.loop - 1]):
                by_pid[str(pid)] = vec.astype(np.float32)
        self.features = {}
        for path in problem_files:
            with open(path) as fh:
                for i, line in enumerate(fh):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    pid = str(row.get("unique_id", f"row/{i}"))
                    if pid in by_pid:
                        self.features[_key(row["problem"])] = by_pid[pid]
        if not self.features:
            raise ValueError("no features matched any problem; check feature_files / problem_files")
        all_feats = np.stack(list(self.features.values()))
        dim = all_feats.shape[1]
        self.raw_features = bool(raw_features)
        if self.raw_features:
            if bias_lr is not None:
                raise ValueError("raw_features uses a bias-free head; drop bias_lr")
            self.mu, self.sd = torch.zeros(dim), torch.ones(dim)
        else:
            self.mu = torch.tensor(all_feats.mean(0))
            self.sd = torch.tensor(all_feats.std(0) + 1e-6)
        torch.manual_seed(seed)
        self.head = torch.nn.Linear(dim, len(self.depths), bias=not self.raw_features)
        torch.nn.init.zeros_(self.head.weight)  # from scratch: uniform over depths
        if self.head.bias is not None:
            torch.nn.init.zeros_(self.head.bias)
        # The features are standardized (mean 0), so a preference shared by all prompts ("k=1 never
        # pays") can only live in the bias. With Adam every parameter moves by ~lr per step, so the
        # weight lr that keeps the 2048-d logits stable (1e-4) leaves the bias almost frozen; bias_lr
        # gives it its own rate. None keeps a single parameter group (older checkpoints load unchanged).
        if bias_lr is None:
            self.opt = torch.optim.Adam(self.head.parameters(), lr=lr)
        else:
            self.opt = torch.optim.Adam([{"params": [self.head.weight], "lr": lr},
                                         {"params": [self.head.bias], "lr": bias_lr}])
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ features
    def lookup(self, problems):
        """(B, d) standardized features for a list of problem texts."""
        missing = [p for p in problems if _key(p) not in self.features]
        if missing:
            raise KeyError(f"{len(missing)} problems have no cached feature, e.g. {missing[0][:80]!r}")
        x = torch.tensor(np.stack([self.features[_key(p)] for p in problems]))
        return (x - self.mu) / self.sd

    def probs(self, x):
        with torch.no_grad():
            return torch.softmax(self.head(x), dim=-1)

    # ------------------------------------------------------------------ acting
    def sample_depths(self, problems, n):
        """Depths for the n interleaved rollouts of each prompt (verl repeats with interleave=True):
        returns an int32 tensor of length len(problems) * n."""
        q = self.probs(self.lookup(problems)).numpy().astype(np.float64)
        q /= q.sum(1, keepdims=True)
        idx = np.stack([self.rng.choice(len(self.depths), size=n, p=row) for row in q])  # (B, n)
        return torch.tensor(np.asarray(self.depths)[idx].reshape(-1), dtype=torch.int32)

    def greedy_depths(self, problems):
        q = self.probs(self.lookup(problems))
        return torch.tensor(np.asarray(self.depths)[q.argmax(1).numpy()], dtype=torch.int32)

    # ------------------------------------------------------------------ learning
    def update(self, problems, depths, advantages, steps=1):
        """REINFORCE step. problems: one entry per sample (the repeated batch); depths, advantages: (N,).
        Returns metrics for logging."""
        x = self.lookup(problems)
        a_idx = torch.tensor([self.depths.index(int(k)) for k in depths])
        adv = torch.as_tensor(advantages, dtype=torch.float32)
        # q(k_i | x_i) before this update = the probability the depth was sampled with (on-policy).
        self.last_sample_prob = self.probs(x).gather(1, a_idx[:, None]).squeeze(1).numpy()
        for _ in range(steps):
            logp = torch.log_softmax(self.head(x), dim=-1)
            chosen = logp.gather(1, a_idx[:, None]).squeeze(1)
            entropy = -(logp.exp() * logp).sum(1).mean()
            loss = -(adv * chosen).mean() - self.entropy_coef * entropy
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        q = self.probs(x)
        metrics = {"depth_policy/loss": loss.item(), "depth_policy/entropy": entropy.item(),
                   "depth_policy/adv_abs_mean": float(adv.abs().mean())}
        for j, k in enumerate(self.depths):
            metrics[f"depth_policy/q_k{k}"] = float(q[:, j].mean())
            metrics[f"depth_policy/sampled_k{k}"] = float((a_idx == j).float().mean())
            mask = a_idx == j
            if mask.any():
                metrics[f"depth_policy/adv_k{k}"] = float(adv[mask].mean())
        return metrics

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self):
        return {"head": self.head.state_dict(), "opt": self.opt.state_dict(), "depths": self.depths,
                "mu": self.mu, "sd": self.sd, "rng": self.rng.bit_generator.state,
                "raw_features": self.raw_features}

    def load_state_dict(self, state):
        if list(state["depths"]) != self.depths:
            raise ValueError(f"checkpoint depths {state['depths']} != {self.depths}")
        if bool(state.get("raw_features", False)) != self.raw_features:  # checkpoints before the option: standardized
            raise ValueError(f"checkpoint raw_features={state.get('raw_features', False)} != {self.raw_features}")
        self.head.load_state_dict(state["head"])
        self.opt.load_state_dict(state["opt"])
        self.mu, self.sd = state["mu"], state["sd"]
        self.rng.bit_generator.state = state["rng"]

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, weights_only=False))


def _key(problem):
    return " ".join(str(problem).split())
