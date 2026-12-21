#!/usr/bin/env python3
"""GPU checks for the model depth policy (depth_policy_model.py).

    python adaptive_depth/common/test_depth_policy_model.py
"""
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from adaptive_depth.common.depth_policy_model import DepthPolicyModel  # noqa: E402

MODEL = "/path/to/models/Ouro-1.4B-Thinking"
PROBLEMS = [f"Compute {a} + {b} * {a}." for a, b in zip(range(10, 42), range(3, 35))]


def main():
    t = time.time()
    pol = DepthPolicyModel(MODEL, depths=(1, 2, 3, 4), loops=1, lr=1e-5, warmup_steps=1)
    print(f"loaded in {time.time() - t:.0f}s; GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    q = pol.probs(PROBLEMS)
    ent = float(-(q * q.log()).sum(1).mean())
    print(f"init: mean q {q.mean(0).numpy().round(3)}, per-problem sd {q.std(0).numpy().round(4)}, entropy {ent:.3f}")
    assert ent > 1.0, "random init should still be close to uniform"
    z = DepthPolicyModel(MODEL, depths=(1, 2, 3, 4), loops=1, init_std=0.0).probs(PROBLEMS)
    assert torch.allclose(z, torch.full_like(z, 0.25)), "init_std=0 must give a uniform policy"
    d = pol.sample_depths(PROBLEMS[:4], n=16)
    assert d.shape == (64,) and set(d.tolist()) <= {1, 2, 3, 4}

    before = {k: v.detach().clone() for k, v in list(pol.backbone.named_parameters())[:3]}
    n = 16
    for step in range(20):  # reward: k=3 is best for every problem
        depths = pol.sample_depths(PROBLEMS, n).numpy()
        rep = [p for p in PROBLEMS for _ in range(n)]
        r = (depths == 3).astype(np.float32)
        adv = r - r.reshape(-1, n).mean(1).repeat(n)
        t = time.time()
        m = pol.update(rep, depths, adv)
        if step in (0, 19):
            print(f"step {step}: update {time.time() - t:.2f}s, q_k3 {m['depth_policy/q_k3']:.3f}, "
                  f"entropy {m['depth_policy/entropy']:.3f}, grad_norm {m['depth_policy/grad_norm']:.3g}, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    q3 = float(pol.probs(PROBLEMS)[:, 2].mean())
    assert q3 > float(q[:, 2].mean()) + 0.05, q3
    moved = [(before[k] - v).abs().max().item() for k, v in list(pol.backbone.named_parameters())[:3]]
    assert max(moved) > 0, "backbone did not move"
    print(f"q_k3 after 20 steps {q3:.3f}; backbone max |dW| {max(moved):.2e}")

    with tempfile.TemporaryDirectory() as tmp:
        pol.save_checkpoint(tmp, 20)
        sizes = {f: os.path.getsize(os.path.join(tmp, f)) / 2**30 for f in os.listdir(tmp)}
        q_ref = pol.probs(PROBLEMS)
        pol2 = DepthPolicyModel(MODEL, depths=(1, 2, 3, 4), loops=1, lr=1e-5, device="cuda:0")
        pol2.load_state_dict(torch.load(os.path.join(tmp, "latest.pt"), weights_only=False)["policy"])
        assert torch.allclose(pol2.probs(PROBLEMS), q_ref, atol=1e-4), "resume state must reproduce the policy"
        assert pol2.updates == pol.updates
        print(f"checkpoint sizes (GiB): {sizes}")
    print("ok")


if __name__ == "__main__":
    main()
