"""CPU tests for the depth policy (adaptive_depth/common/depth_policy.py).

    python adaptive_depth/common/test_depth_policy.py
"""

import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from adaptive_depth.common.depth_policy import DepthPolicy  # noqa: E402


def make_policy(tmp, n=64, d=16, offset=0.0, **kw):
    rng = np.random.default_rng(0)
    pids = [f"p/{i}" for i in range(n)]
    last = (rng.normal(size=(n, 4, d)) + offset).astype(np.float16)  # offset: a component shared by all prompts
    np.savez(os.path.join(tmp, "f.npz"), pid=np.array(pids), last=last)
    with open(os.path.join(tmp, "p.jsonl"), "w") as f:
        for i, p in enumerate(pids):
            f.write(json.dumps({"unique_id": p, "problem": f"Problem  number {i}\n", "answer": "1"}) + "\n")
    probs = [f"Problem number {i}" for i in range(n)]  # whitespace differs: lookup normalizes it
    return DepthPolicy([os.path.join(tmp, "f.npz")], [os.path.join(tmp, "p.jsonl")], **kw), probs, last


def test_sampling_layout_and_uniform_start():
    with tempfile.TemporaryDirectory() as tmp:
        pol, probs, _ = make_policy(tmp)
        q = pol.probs(pol.lookup(probs))
        assert torch.allclose(q, torch.full_like(q, 0.25)), "from scratch must be uniform"
        d = pol.sample_depths(probs[:8], n=6)
        assert d.dtype == torch.int32 and d.shape == (48,)
        assert set(d.tolist()) <= {1, 2, 3, 4}
        d_many = pol.sample_depths(probs, n=50).numpy()
        frac = [(d_many == k).mean() for k in (1, 2, 3, 4)]
        assert all(abs(f - 0.25) < 0.03 for f in frac), frac


def test_reinforce_moves_toward_better_depth():
    """Reward depends on the feature: k=3 is good when x[0] > 0, k=2 otherwise."""
    with tempfile.TemporaryDirectory() as tmp:
        pol, probs, last = make_policy(tmp, n=256, lr=0.05, entropy_coef=0.0)
        x0 = last[:, 1, 0].astype(np.float32)
        n = 8
        for _ in range(200):
            depths = pol.sample_depths(probs, n).numpy()
            rep = np.repeat(np.arange(len(probs)), n)
            best = np.where(x0[rep] > 0, 3, 2)
            r = (depths == best).astype(np.float32)
            adv = r - r.reshape(-1, n).mean(1).repeat(n)  # group-mean baseline (Dr. GRPO)
            pol.update([probs[i] for i in rep], depths, adv)
        q = pol.probs(pol.lookup(probs)).numpy()
        pos, neg = x0 > 0, x0 <= 0
        assert q[pos, 2].mean() > 0.6 and q[neg, 1].mean() > 0.6, (q[pos].mean(0), q[neg].mean(0))
        g = pol.greedy_depths(probs).numpy()
        assert (g[pos] == 3).mean() > 0.8 and (g[neg] == 2).mean() > 0.8


def test_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        pol, probs, _ = make_policy(tmp)
        d = pol.sample_depths(probs, 4).numpy()
        pol.update([p for p in probs for _ in range(4)], d, np.random.default_rng(1).normal(size=len(d)))
        path = os.path.join(tmp, "ck", "pol.pt")
        pol.save(path)
        pol2, _, _ = make_policy(tmp)
        pol2.load(path)
        assert torch.allclose(pol.probs(pol.lookup(probs)), pol2.probs(pol2.lookup(probs)))
        assert (pol.sample_depths(probs, 3) == pol2.sample_depths(probs, 3)).all(), "rng state restored"


def test_missing_problem_raises():
    with tempfile.TemporaryDirectory() as tmp:
        pol, _, _ = make_policy(tmp)
        try:
            pol.lookup(["not a known problem"])
        except KeyError:
            return
        raise AssertionError("expected KeyError")


def _global_preference(pol, probs, steps, n=8):
    """Train on a reward where k=3 is best for every prompt; return the mean q(k=3)."""
    for _ in range(steps):
        depths = pol.sample_depths(probs, n).numpy()
        rep = np.repeat(np.arange(len(probs)), n)
        r = (depths == 3).astype(np.float32)
        adv = r - r.reshape(-1, n).mean(1).repeat(n)
        pol.update([probs[i] for i in rep], depths, adv)
    return float(pol.probs(pol.lookup(probs))[:, 2].mean())


def test_raw_features_learn_shared_preference_without_bias():
    """With raw features the shared component acts as the bias: a preference common to all prompts is learned
    at the weights' lr. Standardized features need the bias, which at the same lr barely moves."""
    with tempfile.TemporaryDirectory() as tmp:
        raw, probs, _ = make_policy(tmp, n=128, offset=2.0, lr=1e-3, entropy_coef=0.0, raw_features=True)
        assert raw.head.bias is None and torch.all(raw.mu == 0) and torch.all(raw.sd == 1)
        std, _, _ = make_policy(tmp, n=128, offset=2.0, lr=1e-3, entropy_coef=0.0)
        q_raw, q_std = _global_preference(raw, probs, 30), _global_preference(std, probs, 30)
        assert q_raw > 0.6, q_raw
        assert q_std < 0.4, q_std


def test_raw_features_roundtrip_and_mode_check():
    with tempfile.TemporaryDirectory() as tmp:
        pol, probs, _ = make_policy(tmp, offset=2.0, raw_features=True)
        d = pol.sample_depths(probs, 4).numpy()
        pol.update([p for p in probs for _ in range(4)], d, np.random.default_rng(1).normal(size=len(d)))
        path = os.path.join(tmp, "ck", "raw.pt")
        pol.save(path)
        again, _, _ = make_policy(tmp, offset=2.0, raw_features=True)
        again.load(path)
        assert torch.allclose(pol.probs(pol.lookup(probs)), again.probs(again.lookup(probs)))
        std, _, _ = make_policy(tmp, offset=2.0)
        try:
            std.load(path)
        except ValueError:
            return
        raise AssertionError("loading a raw-features checkpoint into a standardized head must fail")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
