"""Compute penalty on the GRPO reward for per-sample recurrent depth.

    loops:  R = correct - lambda * k / K
    flops:  R = correct - lambda * (n_tokens * k) / (K * max_response_length)

k is the sample's depth (batch["ut_depth"], see ouro_depth.py; samples without one count as K),
K the model's total_ut_steps. Both penalties are in [0, lambda]. The "flops" form charges the
answer length too, so a model cannot trade loops for a longer chain of thought for free.

The penalty goes on the last response token, where the correctness score sits. The raw
correctness is kept in batch["correct_score"] (per sample) so accuracy metrics stay readable;
use it with Dr. GRPO (no std normalization), otherwise all-correct groups turn the small penalty
differences into advantages of about +-1 and lambda stops controlling the trade-off.
"""

import torch

PENALTY_MODES = ("loops", "flops")


def apply_compute_penalty(reward_tensor, batch, lam, mode, max_depth, max_response_length):
    """Return (penalized reward_tensor, metrics); stores correct_score and compute_penalty in batch."""
    if mode not in PENALTY_MODES:
        raise ValueError(f"unknown compute penalty {mode!r}; choose from {PENALTY_MODES}")
    response_mask = batch.batch["response_mask"]
    n_tokens = response_mask.sum(-1).float()
    if "ut_depth" in batch.batch.keys():
        depth = batch.batch["ut_depth"].to(reward_tensor.device).float()
        depth = torch.where(depth <= 0, torch.full_like(depth, max_depth), depth)
    else:
        depth = torch.full_like(n_tokens, float(max_depth))

    if mode == "loops":
        penalty = lam * depth / max_depth
    else:
        penalty = lam * (n_tokens.to(depth.device) * depth) / (max_depth * max_response_length)

    correct = reward_tensor.sum(-1)
    last = (n_tokens.long() - 1).clamp(min=0).to(reward_tensor.device)
    penalized = reward_tensor.clone()
    penalized[torch.arange(penalized.shape[0], device=penalized.device), last] -= penalty.to(penalized.dtype)

    batch.batch["correct_score"] = correct
    batch.batch["compute_penalty"] = penalty
    metrics = {
        "reward/correct_mean": correct.float().mean().item(),
        "reward/compute_penalty_mean": penalty.float().mean().item(),
        "reward/total_mean": penalized.sum(-1).float().mean().item(),
    }
    return penalized, metrics


def group_advantage(scores, groups, std_norm=False, eps=1e-6):
    """Outcome advantage of each sample: its score minus the mean score of its group (optionally divided by the
    group's std). scores: (N,) tensor; groups: N hashable keys. A sample alone in its group gets 0 (no baseline).

    Joint LM + depth-head training uses two groupings of the same rollouts:
      head  groups = prompt uid,          scores = correct - lambda * cost  (the depth is the head's action)
      LM    groups = (prompt uid, depth), scores = correct (+ KL)           (the LM did not choose the depth, so
            each response is judged only against responses generated at the same depth)
    """
    scores = scores.float()
    index = {}
    ids = torch.tensor([index.setdefault(g, len(index)) for g in groups], device=scores.device)
    count = torch.zeros(len(index), device=scores.device).index_add_(0, ids, torch.ones_like(scores))
    mean = torch.zeros(len(index), device=scores.device).index_add_(0, ids, scores) / count
    adv = scores - mean[ids]
    if std_norm:
        var = torch.zeros(len(index), device=scores.device).index_add_(0, ids, adv ** 2) / (count - 1).clamp(min=1)
        adv = adv / (var.sqrt()[ids] + eps)
    return torch.where(count[ids] > 1, adv, torch.zeros_like(adv))
