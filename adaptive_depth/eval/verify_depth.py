#!/usr/bin/env python3
"""Check that the depth override really changes the model, and that vLLM matches HF at that depth.

For one k: greedy-decode a few MATH-500 prompts with vLLM (depth set through config.json,
as in depth_sweep.py) and with HF modeling_ouro.py at the same depth, then report how many
leading tokens agree. Run it for k=1 and k=4: both should agree with HF for most of the
prefix (bf16 kernels can diverge eventually), and k=1 outputs should differ from k=4.

    python adaptive_depth/eval/verify_depth.py --k 1 --out_dir /tmp/verify
"""

import argparse
import gc
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common import REPO_ROOT, DEFAULT_MATH500, build_prompt, load_problems, make_depth_model_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--model_path", default=os.path.join(REPO_ROOT, "models", "Ouro-1.4B-Thinking"))
    p.add_argument("--data_file", default=DEFAULT_MATH500)
    p.add_argument("--n_prompts", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    rows = load_problems(args.data_file, args.n_prompts)
    prompts = [build_prompt(r["problem"], tokenizer) for r in rows]
    depth_model = make_depth_model_dir(args.model_path, args.k, args.out_dir)

    llm = LLM(model=depth_model, tokenizer=args.model_path, trust_remote_code=True, dtype="bfloat16",
              gpu_memory_utilization=0.4, max_model_len=4096, seed=0)
    greedy = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    vllm_ids = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, greedy)]
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(depth_model, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    assert model.config.total_ut_steps == args.k, model.config.total_ut_steps
    report = []
    for prompt, v_ids in zip(prompts, vllm_ids):
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
        h_ids = out[0, enc.input_ids.shape[1]:].tolist()
        agree = next((i for i, (a, b) in enumerate(zip(v_ids, h_ids)) if a != b), min(len(v_ids), len(h_ids)))
        report.append({"agree_prefix": agree, "vllm_len": len(v_ids), "hf_len": len(h_ids),
                       "vllm_text": tokenizer.decode(v_ids[:64]), "hf_text": tokenizer.decode(h_ids[:64])})
        print(f"k={args.k} agree {agree}/{min(len(v_ids), len(h_ids))} tokens | vLLM: {report[-1]['vllm_text']!r}")
    with open(os.path.join(args.out_dir, f"verify_k{args.k}.json"), "w") as f:
        json.dump({"k": args.k, "prompts": report}, f, indent=2)


if __name__ == "__main__":
    main()
