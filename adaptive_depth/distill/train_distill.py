#!/usr/bin/env python3
"""ouro -> fair distillation: train Ouro so that fair_impl (real exit) matches ouro_impl at the same q.

Data: pre-generated ouro_impl trajectories (gen_teacher.py), each with its own q. Per step, `batch_size`
trajectories (global, over all ranks). For each trajectory:
    teacher = frozen original Ouro (HF bf16), its own exit_threshold mode at q  (= ouro_impl)
    student = trained Ouro (fp32 master weights, bf16 compute), fair_impl at q (ouro_exit_hf.exit_forward)
    loss    = full-vocab reverse KL(p_student || p_teacher) on the positions that predict response tokens
              (prompt masked), averaged over all response tokens of the global batch.
The exit gate is frozen (no grad, excluded from the optimizer). Exit decisions carry no gradient.

DDP by hand: each rank runs its share of the batch one sequence at a time (gradient accumulation), then the
gradients are summed over ranks. Sequences are assigned to ranks by length (longest first, to the least loaded
rank). Checkpoints (bf16 HF dirs, loadable by vLLM and the eval sweep) every --save_every steps and at the end.

    torchrun --nproc_per_node 4 adaptive_depth/distill/train_distill.py --traj '<gen dir>/traj*.jsonl' \
        --out_dir <run dir> --max_steps 400 --batch_size 64 --lr 1e-6

Mixing in student (fair_impl) trajectories: --traj_b '<student gen>/filtered.jsonl' --mix_b 0.5 puts
round(mix_b * batch_size) pool-B trajectories in every batch (each pool shuffled and cycled on its own). The
teacher scores them the same way. --model_path sets the student init (e.g. a checkpoint), --teacher_path the
teacher (always the original model).
"""

import argparse
import datetime
import glob
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ouro_exit_hf import exit_forward, lm_logits, reverse_kl, teacher_logits  # noqa: E402

MODEL = "/path/to/models/Ouro-1.4B-Thinking"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj", required=True, help="glob of trajectory JSONL files; several globs comma-separated")
    p.add_argument("--model_path", default=MODEL, help="student init")
    p.add_argument("--teacher_path", default=MODEL)
    p.add_argument("--traj_b", default=None, help="second trajectory pool (e.g. filtered student trajectories)")
    p.add_argument("--mix_b", type=float, default=0.5, help="fraction of each batch drawn from --traj_b")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_steps", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=64, help="trajectories per step (global)")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=40)
    p.add_argument("--kl_chunk", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb_project", default="ouro-to-fair-distill")
    p.add_argument("--run_name", default=None)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--backend", default="nccl", help="nccl, or gloo (CPU) if NCCL cannot connect the ranks")
    p.add_argument("--init_timeout_h", type=float, default=0.5, help="process-group init / collective timeout")
    return p.parse_args()


def load_traj(pattern):
    rows = []
    files = sorted({f for p in pattern.split(",") for f in glob.glob(p)})
    assert files, f"no trajectory files match {pattern}"
    for f in files:
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def batches(rows, batch_size, seed):
    """Endless stream of batches: shuffled epochs (seeded), each trajectory once per epoch."""
    assert len(rows) >= batch_size, (len(rows), batch_size)
    epoch = 0
    while True:
        order = list(range(len(rows)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for a in range(0, len(order) - batch_size + 1, batch_size):
            yield epoch, [rows[i] for i in order[a:a + batch_size]]
        epoch += 1


def assign(batch, world):
    """Longest-first to the least-loaded rank (cost ~ tokens). Returns per-rank lists of indices."""
    load, parts = [0] * world, [[] for _ in range(world)]
    for i in sorted(range(len(batch)), key=lambda i: -len(batch[i]["prompt_ids"]) - batch[i]["n_tokens"]):
        r = min(range(world), key=lambda r: load[r])
        parts[r].append(i)
        load[r] += len(batch[i]["prompt_ids"]) + batch[i]["n_tokens"]
    return parts


def save_ckpt(model, src, dst):
    """bf16 HF dir: weights from the trained model + every non-weight file of the original (code, tokenizer)."""
    os.makedirs(dst, exist_ok=True)
    sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    model.save_pretrained(dst, state_dict=sd, safe_serialization=True)
    for name in os.listdir(src):
        if name.endswith(".safetensors") or name in ("config.json", ".cache") or os.path.isdir(os.path.join(src, name)):
            continue
        shutil.copy(os.path.join(src, name), dst)
    cfg = json.load(open(os.path.join(src, "config.json")))  # keep the original config (dtype bf16 etc.)
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)


def main():
    args = parse_args()
    # Long timeout: with run_distill_1gpu.slurm each rank is its own 1-GPU job and waits here for the others.
    dist.init_process_group(args.backend, timeout=datetime.timedelta(hours=args.init_timeout_h))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(args.seed)
    from transformers import AutoModelForCausalLM

    student = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.float32,
                                                   attn_implementation="sdpa").to(dev)
    student.train()
    student.model.early_exit_gate.requires_grad_(False)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").to(dev).eval()
    teacher.requires_grad_(False)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    gate0 = student.model.early_exit_gate.weight.detach().clone()

    rows = load_traj(args.traj)
    rows_b = load_traj(args.traj_b) if args.traj_b else []
    for r in rows:
        r["_src"] = 0
    for r in rows_b:
        r["_src"] = 1
    n_b = round(args.mix_b * args.batch_size) if rows_b else 0
    n_resp = sum(r["n_tokens"] for r in rows)
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        json.dump(vars(args) | {"n_traj": len(rows), "n_response_tokens": n_resp, "world": world, "n_traj_b": len(rows_b),
                                "n_response_tokens_b": sum(r["n_tokens"] for r in rows_b), "per_batch_b": n_b},
                  open(os.path.join(args.out_dir, "args.json"), "w"), indent=2)
        print(f"{len(rows)} trajectories, {n_resp} response tokens, {len(rows) // args.batch_size} steps/epoch, "
              f"world {world}; pool B {len(rows_b)} trajectories, {n_b} per batch", flush=True)
        wb = None
        if not args.no_wandb:
            import wandb
            wb = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args) | {"n_traj": len(rows)},
                            dir=args.out_dir)
        log_f = open(os.path.join(args.out_dir, "train_log.jsonl"), "a")

    stream = batches(rows, args.batch_size - n_b, args.seed)
    stream_b = batches(rows_b, n_b, args.seed + 1) if n_b else None
    for step in range(1, args.max_steps + 1):
        t0 = time.time()
        epoch, batch = next(stream)
        epoch_b = None
        if stream_b:
            epoch_b, batch_b = next(stream_b)
            batch = batch + batch_b
        mine = assign(batch, world)[rank]
        n_tok_global = sum(r["n_tokens"] for r in batch)
        opt.zero_grad(set_to_none=True)
        # per-q sums (this rank): kl, tokens, student exit depth, teacher-vs-vLLM logprob gap
        acc = defaultdict(lambda: torch.zeros(5, dtype=torch.float64))
        acc_src = torch.zeros(2, 2, dtype=torch.float64)  # [pool A, pool B] x [kl sum, tokens]
        for i in mine:
            r = batch[i]
            P, R = len(r["prompt_ids"]), r["n_tokens"]
            if R == 0:
                continue
            ids = torch.tensor((r["prompt_ids"] + r["response_ids"])[:-1], device=dev)  # last token predicts nothing
            sl = slice(P - 1, P - 1 + R)  # positions whose next token is a response token
            lt = teacher_logits(teacher, ids, r["q"])[sl]
            out = exit_forward(student, ids, r["q"], "fair", dtype=torch.bfloat16, grad_ckpt=True)
            kl = reverse_kl(student, out.hidden[0, sl], lt, chunk=args.kl_chunk)
            (kl.sum() / n_tok_global).backward()
            with torch.no_grad():
                tgt = torch.tensor(r["response_ids"], device=dev)
                t_lp = torch.log_softmax(lt.float(), -1).gather(1, tgt[:, None])[:, 0]
                v_lp = torch.tensor([x if x is not None else float("nan") for x in r["response_logprobs"]], device=dev)
                gap = (t_lp - v_lp).abs().nansum().item()
            acc[r["q"]] += torch.tensor([kl.sum().item(), R, (out.exit_step[sl] + 1).sum().item(), gap, 1],
                                        dtype=torch.float64)
            acc_src[r["_src"]] += torch.tensor([kl.sum().item(), R], dtype=torch.float64)
            del lt, out, kl
        # sum gradients over ranks (each rank's loss is already divided by the global token count)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
        opt.step()

        # gather per-q stats
        qs = sorted({r["q"] for r in rows + rows_b})
        stats = torch.stack([acc[q] if q in acc else torch.zeros(5, dtype=torch.float64) for q in qs]).to(dev)
        dist.all_reduce(stats)
        stats = stats.cpu()
        acc_src = acc_src.to(dev)
        dist.all_reduce(acc_src)
        acc_src = acc_src.cpu()
        if rank == 0:
            tot = stats.sum(0)
            rec = {"step": step, "epoch": epoch, "loss": tot[0].item() / tot[1].item(), "grad_norm": gnorm,
                   "tokens": int(tot[1].item()), "student_depth": tot[2].item() / tot[1].item(),
                   "teacher_vs_vllm_logprob_gap": tot[3].item() / tot[1].item(), "sec": time.time() - t0}
            if n_b:  # the logprob gap above is only meaningful for pool A (teacher-generated) trajectories
                rec |= {"epoch_b": epoch_b, "loss/pool_a": acc_src[0, 0].item() / max(1, acc_src[0, 1].item()),
                        "loss/pool_b": acc_src[1, 0].item() / max(1, acc_src[1, 1].item()),
                        "tokens/pool_b": int(acc_src[1, 1].item())}
            for q, s in zip(qs, stats.tolist()):
                if s[1] > 0:
                    rec[f"loss/q{q}"] = s[0] / s[1]
                    rec[f"student_depth/q{q}"] = s[2] / s[1]
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if wb:
                wb.log(rec, step=step)
            print(f"step {step} ep {epoch} loss {rec['loss']:.4f} gnorm {gnorm:.3f} depth {rec['student_depth']:.3f} "
                  f"tok {rec['tokens']} lp-gap {rec['teacher_vs_vllm_logprob_gap']:.3f} {rec['sec']:.0f}s", flush=True)
        if step % args.save_every == 0 or step == args.max_steps:
            if rank == 0:
                assert torch.equal(student.model.early_exit_gate.weight, gate0), "gate changed"
                save_ckpt(student, args.teacher_path, os.path.join(args.out_dir, f"step_{step}"))
                open(os.path.join(args.out_dir, f"step_{step}", "DONE"), "w").close()  # eval watcher picks it up
                print(f"saved step_{step}", flush=True)
            dist.barrier()
    if rank == 0 and wb:
        wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
