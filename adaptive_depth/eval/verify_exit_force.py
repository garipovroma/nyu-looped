#!/usr/bin/env python3
"""In-vLLM check of the exit-gate patch (ouro_exit_gate.py), independent of HF.

Real exit with every token forced to exit at loop d must equal a plain (unpatched) d-loop engine: a token that
stops at loop d leaves only loops <= d of state behind, exactly like total_ut_steps = d. Select mode forced at d
does not (later tokens see deeper K/V), so it is reported for contrast.

    python verify_exit_force.py plain --k 2 --out x.json      # unpatched engine with total_ut_steps = 2
    python verify_exit_force.py patched --out y.json          # patched 4-loop engine, real/select x force 1..3, q=1
    python verify_exit_force.py compare --plain a1.json a2.json a3.json --patched y.json
"""
import argparse
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from common import REPO_ROOT, build_prompt, load_problems, make_depth_model_dir

sys.path.insert(0, REPO_ROOT)

MODEL = "/path/to/models/Ouro-1.4B-Thinking"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["plain", "patched", "depthpatch", "compare", "switch"])
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--work", default="/path/to/runs/eval/exit-gate/verify")
    ap.add_argument("--n_problems", type=int, default=6)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--plain", nargs="*")
    ap.add_argument("--patched")
    args = ap.parse_args()

    if args.what == "compare":
        plain = {}
        for f in args.plain:
            d = json.load(open(f))
            plain[d["k"]] = d["gens"]
        pat = json.load(open(args.patched))
        ok = True
        for key, gens in pat["gens"].items():
            mode, d = key.split(":")
            ref = plain[int(d)]
            pref = [next((n for n, (a, b) in enumerate(zip(g, r)) if a != b), min(len(g), len(r))) for g, r in zip(gens, ref)]
            exact = sum(g == r for g, r in zip(gens, ref))
            print(f"{mode:6s} force d={d}: identical to plain k={d} on {exact}/{len(ref)} prompts; common prefix {pref}")
            if mode == "real" and exact < len(ref) - 1:
                ok = False
        print("PASS" if ok else "FAIL")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompts = [build_prompt(r["problem"], tok) for r in load_problems("dapo17k_eval512", args.n_problems)]
    if args.what in ("patched", "switch"):
        from adaptive_depth.common import ouro_exit_gate
        ouro_exit_gate.patch_vllm()
    if args.what == "depthpatch":  # the repo's older per-sample depth patch, for comparison
        from adaptive_depth.common import ouro_depth
        ouro_depth.patch_vllm()
    os.makedirs(args.work, exist_ok=True)
    llm = LLM(model=make_depth_model_dir(MODEL, args.k if args.what == "plain" else 4, args.work), tokenizer=MODEL,
              trust_remote_code=True, dtype=args.dtype, gpu_memory_utilization=0.6, max_model_len=4096, seed=0,
              enforce_eager=args.eager, enable_prefix_caching=False)
    if args.what == "plain":
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))
        json.dump({"k": args.k, "gens": [list(o.outputs[0].token_ids) for o in outs]}, open(args.out, "w"))
        return
    gens = {}
    if args.what == "switch":
        # depth switch a->b at generated token S: tokens < S must match a run forced at depth a, and the depth
        # counts must be exactly S at depth a and n - S at depth b.
        S, ok = 64, True
        for a, b in ((3, 2), (2, 3)):
            def run(extra):
                sps = []
                for i, _ in enumerate(prompts):
                    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
                    sp.extra_args = dict(extra, exit_q=1.0, exit_mode="real", exit_slot=i + 1)
                    sps.append(sp)
                ouro_exit_gate.reset_counts()
                outs = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sps)]
                return outs, ouro_exit_gate.read_counts(range(1, len(prompts) + 1))
            ref, _ = run({"exit_force": a})
            sw, counts = run({"exit_force": a, "exit_force_switch": [S, b]})
            refb, _ = run({"exit_force": b})
            for i, (g, r, rb) in enumerate(zip(sw, ref, refb)):
                pref = next((n for n, (x, y) in enumerate(zip(g, r)) if x != y), min(len(g), len(r)))
                c = [int(round(x)) for x in counts[i + 1]]
                want = [0] * 4; want[a - 1] += min(S, len(g)); want[b - 1] += max(len(g) - S, 0)
                good = pref >= min(S, len(g)) and c == want
                ok &= good
                print(f"{a}->{b} prompt {i}: common prefix with forced {a} = {pref} (need >= {S}), "
                      f"differs from forced {b}: {g != rb}, counts {c} want {want} {'OK' if good else 'BAD'}")
        print("PASS" if ok else "FAIL")
        return
    if args.what == "depthpatch":
        for d in (1, 2, 3):
            sps = []
            for _ in prompts:
                sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
                sp.extra_args = {"ut_depth": d}
                sps.append(sp)
            gens[f"depthpatch:{d}"] = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sps)]
        json.dump({"gens": gens}, open(args.out, "w"))
        return
    for mode in ("real", "select"):
        for d in (1, 2, 3):
            sps = []
            for _ in prompts:
                sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
                sp.extra_args = {"exit_q": 1.0, "exit_mode": mode, "exit_force": d, "exit_slot": 0}
                sps.append(sp)
            gens[f"{mode}:{d}"] = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sps)]
    json.dump({"gens": gens}, open(args.out, "w"))


if __name__ == "__main__":
    main()
