#!/usr/bin/env python3
"""CPU checks for the compute penalty (depth_reward.py).

    python adaptive_depth/common/test_depth_reward.py
"""

import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from adaptive_depth.common.depth_reward import apply_compute_penalty, group_advantage  # noqa: E402


def main():
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    reward = torch.zeros(3, 5)
    reward[0, 2] = 1  # correct, 3 tokens, k=2
    reward[2, 0] = 1  # correct, 1 token, k=0 (= all loops)
    batch = types.SimpleNamespace(batch={"response_mask": mask, "ut_depth": torch.tensor([2, 4, 0])})

    # loops: R = correct - lambda * k / K, on the last response token.
    r, metrics = apply_compute_penalty(reward, batch, 0.1, "loops", 4, 5)
    assert torch.allclose(r.sum(-1), torch.tensor([0.95, -0.1, 0.9])), r.sum(-1)
    assert abs(r[0, 2].item() - 0.95) < 1e-6 and r[0, 3].item() == 0
    assert batch.batch["correct_score"].tolist() == [1.0, 0.0, 1.0]
    assert abs(metrics["reward/correct_mean"] - 2 / 3) < 1e-6

    # flops: R = correct - lambda * n_tokens * k / (K * max_len).
    r, _ = apply_compute_penalty(reward, batch, 0.1, "flops", 4, 5)
    assert torch.allclose(r.sum(-1), torch.tensor([1 - 0.03, -0.1, 1 - 0.02])), r.sum(-1)

    # No ut_depth in the batch: every sample counts as K.
    r, _ = apply_compute_penalty(reward, types.SimpleNamespace(batch={"response_mask": mask}), 0.1, "loops", 4, 5)
    assert torch.allclose(r.sum(-1), torch.tensor([0.9, -0.1, 0.9]))
    print("depth_reward OK: loops, flops, no-depth (= K)")


def test_group_advantage():
    # One prompt, 8 rollouts: 4 at k=2 (1 correct), 4 at k=3 (3 correct).
    correct = torch.tensor([1., 0, 0, 0, 1, 1, 1, 0])
    k = [2, 2, 2, 2, 3, 3, 3, 3]
    # Head: one baseline per prompt (0.5): k=3 rollouts get credit for the depth.
    head = group_advantage(correct, ["p"] * 8)
    assert torch.allclose(head, correct - 0.5)
    # LM: one baseline per (prompt, depth): 0.25 at k=2, 0.75 at k=3; each depth's advantages sum to 0,
    # so the LM is not pushed toward or away from responses for the depth it was given.
    lm = group_advantage(correct, [("p", d) for d in k])
    assert torch.allclose(lm, torch.tensor([.75, -.25, -.25, -.25, .25, .25, .25, -.75]))
    assert abs(lm[:4].sum().item()) < 1e-6 and abs(lm[4:].sum().item()) < 1e-6
    # A rollout alone at its depth has no baseline: advantage 0.
    lone = group_advantage(torch.tensor([1., 0, 1]), [("p", 2), ("p", 3), ("p", 3)])
    assert lone[0].item() == 0 and torch.allclose(lone[1:], torch.tensor([-.5, .5]))
    # std normalization: unit-scale advantages within a group.
    s = group_advantage(torch.tensor([1., 0, 1, 0]), ["p"] * 4, std_norm=True)
    assert torch.allclose(s.abs(), torch.full((4,), 0.5 / (1 / 3) ** 0.5), atol=1e-4)


if __name__ == "__main__":
    main()
    test_group_advantage()
    print("ok  group_advantage")
