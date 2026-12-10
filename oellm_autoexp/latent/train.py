"""Train one latent-reasoning method (nocot | cot | rim | coconut) with LoRA on a frozen HF causal LM.

Single process or torchrun (data parallel; gradients of the small trainable set are all-reduced by hand).
Phases (each resets AdamW and the LR schedule):

  nocot / cot : one SFT phase
  rim         : stage 1 (T blocks, step readouts annealed) -> stage 2 (K fixed blocks, answer readouts)
  coconut     : stages 1..max_stage (k*c thoughts replace the first k steps) -> final stage (max_stage*c
                thoughts, no language steps); initialise from a CoT run with --init-from

Resumable: <out>/ckpt/last.pt (trainable weights + optimizer + phase/step), written every --save-every-min and
when --time-budget runs out (exit 0, no DONE file). The next invocation with the same --out continues. At the
end: <out>/final.pt, the test evaluation (<out>/eval.json) and <out>/DONE.

  python -m oellm_autoexp.latent.train --method rim --model <hf dir> --data <data dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .coconut import coconut_loss
from .data import PieceTokenizer, load_problems
from .layout import Special, coconut_sample, collate, rim_sample, sft_sample
from .model import LatentLM


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=["nocot", "cot", "rim", "coconut"])
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="dir with gsm8k_aug_{train,validation,test}.parquet + gsm_hard.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--epochs", type=float, default=3.0, help="SFT epochs / RiM stage-1 epochs / Coconut epochs per stage")
    p.add_argument("--epochs2", type=float, default=1.0, help="RiM stage-2 epochs / Coconut final-stage epochs")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr2", type=float, default=1e-4, help="RiM stage 2 / Coconut final stage")
    p.add_argument("--warmup", type=float, default=0.04)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch", type=int, default=128, help="global batch (samples)")
    p.add_argument("--micro-tokens", type=int, default=16384, help="padded tokens per micro-batch")
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=float, default=128.0)
    p.add_argument("--targets", default="q_proj,v_proj")
    p.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout (phase 1)")
    p.add_argument("--dropout2", type=float, default=0.1, help="LoRA dropout (RiM stage 2 / Coconut final)")
    p.add_argument("--attn-dropout2", type=float, default=0.0)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--m", type=int, default=2)
    p.add_argument("--anneal-end", type=float, default=1.0)
    p.add_argument("--coconut-c", type=int, default=2)
    p.add_argument("--coconut-max-stage", type=int, default=3)
    p.add_argument("--init-from", default="", help="trainable state (.pt) to start from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every-min", type=float, default=15.0)
    p.add_argument("--time-budget", type=float, default=0.0, help="seconds; save + exit 0 when exceeded")
    p.add_argument("--no-final-eval", action="store_true")
    p.add_argument("--eval-limit", type=int, default=0)
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- setup


def setup_dist():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        return rank, world, torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, dev


def load_model(path: str, device, args) -> tuple[LatentLM, object, Special]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa").to(device)
    model = LatentLM(base, num_new=5, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.dropout,
                     targets=tuple(args.targets.split(",")), seed=args.seed)
    if args.method in ("nocot", "cot"):
        model.new_emb.requires_grad_(False)
    return model, tok, Special.from_vocab(model.vocab)


def data_paths(d: str) -> dict[str, Path]:
    d = Path(d)
    return {"train": d / "gsm8k_aug_train.parquet", "val": d / "gsm8k_aug_validation.parquet",
            "test": d / "gsm8k_aug_test.parquet", "hard": d / "gsm_hard.jsonl"}


# ----------------------------------------------------------------------------- phases


def make_phases(args, n_train: int, sp: Special) -> list[dict]:
    spe = math.ceil(n_train / args.batch)
    steps = lambda ep: max(1, int(round(ep * spe)))
    if args.method in ("nocot", "cot"):
        cot = args.method == "cot"
        return [dict(name="sft", steps=steps(args.epochs), lr=args.lr, dropout=args.dropout, attn_dropout=0.0,
                     build=lambda pc, p: sft_sample(pc, cot))]
    if args.method == "rim":
        kw = dict(num_blocks=args.num_blocks, m=args.m, anneal_end=args.anneal_end)
        return [
            dict(name="s1", steps=steps(args.epochs), lr=args.lr, dropout=args.dropout, attn_dropout=0.0,
                 build=lambda pc, p: rim_sample(pc, sp, 1, progress=p, **kw)),
            dict(name="s2", steps=steps(args.epochs2), lr=args.lr2, dropout=args.dropout2, attn_dropout=args.attn_dropout2,
                 build=lambda pc, p: rim_sample(pc, sp, 2, **kw)),
        ]
    if args.method == "coconut":
        c, ms = args.coconut_c, args.coconut_max_stage
        out = [dict(name=f"c{k}", steps=steps(args.epochs), lr=args.lr, dropout=args.dropout, attn_dropout=0.0, coconut=True,
                    build=(lambda k: lambda pc, p: coconut_sample(pc, sp, k, c, ms))(k)) for k in range(1, ms + 1)]
        out.append(dict(name="final", steps=steps(args.epochs2), lr=args.lr2, dropout=args.dropout2, attn_dropout=args.attn_dropout2,
                        coconut=True, build=lambda pc, p: coconut_sample(pc, sp, ms + 1, c, ms)))
        return out
    raise ValueError(args.method)


def lr_at(step: int, total: int, peak: float, warmup: float) -> float:
    w = max(1, int(warmup * total))
    if step < w:
        return peak * (step + 1) / w
    prog = (step - w) / max(1, total - w)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def micro_batches(samples: list[dict], micro_tokens: int, coconut: bool) -> list[list[dict]]:
    length = (lambda s: len(s["head"]) + s["n_latent"] + len(s["tail"])) if coconut else (lambda s: len(s["ids"]))
    order = sorted(samples, key=length)
    out, cur, mx = [], [], 0
    for s in order:
        L = length(s)
        if cur and max(mx, L) * (len(cur) + 1) > micro_tokens:
            out.append(cur)
            cur, mx = [], 0
        cur.append(s)
        mx = max(mx, L)
    if cur:
        out.append(cur)
    return out


def make_optimizer(model: LatentLM, args, lr: float):
    decay = [p for lo in model.loras for p in (lo.lora_a, lo.lora_b)]
    groups = [{"params": decay, "weight_decay": args.weight_decay}]
    if model.new_emb.requires_grad:
        groups.append({"params": [model.new_emb], "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8, fused=torch.cuda.is_available())


def save_atomic(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- main


def main(argv=None):
    args = parse_args(argv)
    rank, world, device = setup_dist()
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps({**vars(args), "_gpus": world}, indent=1))
    t_start = time.time()
    model, tok, sp = load_model(args.model, device, args)
    paths = data_paths(args.data)
    train = load_problems(paths["train"], args.train_limit or None)
    pcs = PieceTokenizer(tok)(train)
    phases = make_phases(args, len(pcs), sp)
    pad = tok.eos_token_id

    ck = out / "ckpt" / "last.pt"
    phase_i, step = 0, 0
    opt_state = None
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_trainable_state(st["model"])
        phase_i, step, opt_state = st["phase"], st["step"], st["opt"]
        if rank == 0:
            print(f"resumed phase {phase_i} step {step}", flush=True)
    elif args.init_from:
        model.load_trainable_state(torch.load(args.init_from, map_location="cpu", weights_only=False))
        if rank == 0:
            print(f"initialised from {args.init_from}", flush=True)

    params = model.trainable_parameters()
    n_train = sum(p.numel() for p in params)
    if rank == 0:
        print(f"method {args.method} train {len(pcs)} world {world} trainable {n_train / 1e6:.2f}M "
              f"phases {[(p['name'], p['steps']) for p in phases]}", flush=True)
    log_f = open(out / "metrics.jsonl", "a") if rank == 0 else None
    last_save = time.time()
    stop = False

    val = None
    if rank == 0 and args.eval_every > 0:
        val_p = load_problems(paths["val"], 200)
        val = (PieceTokenizer(tok)(val_p), [p.answer for p in val_p])

    while phase_i < len(phases) and not stop:
        ph = phases[phase_i]
        model.set_dropout(ph["dropout"], ph["attn_dropout"])
        opt = make_optimizer(model, args, ph["lr"])
        if opt_state is not None:
            opt.load_state_dict(opt_state)
            opt_state = None
        spe = math.ceil(len(pcs) / args.batch)
        model.train()
        t_log, tok_log = time.time(), 0
        acc = {"ce_sum": 0.0, "w_sum": 0.0}
        while step < ph["steps"]:
            if args.time_budget:
                flag = torch.tensor([float(time.time() - t_start > args.time_budget)], device=device)
                if world > 1:
                    dist.broadcast(flag, 0)  # rank 0 decides, so every rank stops at the same step
                if flag.item() > 0:
                    stop = True
                    break
            ep, bi = divmod(step, spe)
            g = torch.Generator().manual_seed(args.seed * 100003 + phase_i * 1009 + ep)
            perm = torch.randperm(len(pcs), generator=g)
            idx = perm[bi * args.batch : (bi + 1) * args.batch].tolist()
            progress = step / ph["steps"]
            samples = [ph["build"](pcs[i], progress) for i in idx]
            coconut = ph.get("coconut", False)
            if coconut:
                denom = float(sum(len(s["tail"]) - 1 for s in samples))
            else:
                denom = float(sum(sum(s["weights"]) for s in samples))
            mine = samples[rank::world]
            lr = lr_at(step, ph["steps"], ph["lr"], args.warmup)
            for gr in opt.param_groups:
                gr["lr"] = lr
            for mb in micro_batches(mine, args.micro_tokens, coconut):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if coconut:
                        loss, stt = coconut_loss(model, mb, pad, denom, device)
                    else:
                        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in collate(mb, pad).items()}
                        loss, stt = model.packed_loss(batch, denom)
                loss.backward()
                acc["ce_sum"] += stt["ce_sum"]
                acc["w_sum"] += stt["w_sum"]
                tok_log += stt["tokens"]
            flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
            if world > 1:
                dist.all_reduce(flat)
            gnorm = float(flat.norm())
            clip = min(1.0, 1.0 / (gnorm + 1e-6))
            o = 0
            for p in params:
                n = p.numel()
                p.grad = (flat[o : o + n] * clip).view_as(p).to(p.dtype)
                o += n
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == ph["steps"]:
                t = torch.tensor([acc["ce_sum"], acc["w_sum"], float(tok_log)], device=device)
                if world > 1:
                    dist.all_reduce(t)
                dt = time.time() - t_log
                rec = {"phase": ph["name"], "step": step, "of": ph["steps"], "loss": float(t[0] / max(t[1], 1e-9)),
                       "lr": lr, "gnorm": gnorm, "progress": progress, "label_tok_per_s": float(t[2]) / dt,
                       "s_per_step": dt / args.log_every, "elapsed_min": (time.time() - t_start) / 60}
                if rank == 0:
                    print(json.dumps(rec), flush=True)
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                acc = {"ce_sum": 0.0, "w_sum": 0.0}
                t_log, tok_log = time.time(), 0
            if val is not None and rank == 0 and (step % args.eval_every == 0 or step == ph["steps"]):
                from .decode import evaluate

                model.eval()
                r = evaluate(model, tok, args.method, val[0], val[1], sp, batch_size=100, device=device,
                             **eval_kw(args, args.method))
                model.train()
                rec = {"phase": ph["name"], "step": step, "val_acc": r["acc"], "val_gen_tokens": r["gen_tokens_mean"]}
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            if rank == 0 and time.time() - last_save > 60 * args.save_every_min:
                save_atomic({"model": model.trainable_state(), "opt": opt.state_dict(), "phase": phase_i, "step": step}, ck)
                last_save = time.time()
            if world > 1 and step % 50 == 0:
                dist.barrier()
        if stop:
            if rank == 0:
                save_atomic({"model": model.trainable_state(), "opt": opt.state_dict(), "phase": phase_i, "step": step}, ck)
                print(f"time budget reached at phase {ph['name']} step {step}; saved", flush=True)
            break
        if rank == 0:
            save_atomic(model.trainable_state(), out / f"phase_{ph['name']}.pt")
        phase_i, step = phase_i + 1, 0
        if rank == 0:
            save_atomic({"model": model.trainable_state(), "opt": None, "phase": phase_i, "step": 0}, ck)

    if not stop and rank == 0:
        save_atomic(model.trainable_state(), out / "final.pt")
        if not args.no_final_eval:
            from .evaluate import run_eval

            res = run_eval(model, tok, sp, args.method, args.data, device, args, limit=args.eval_limit or None)
            (out / "eval.json").write_text(json.dumps(res, indent=1))
            print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, dict))}), flush=True)
        (out / "DONE").write_text(f"{time.time() - t_start:.0f} s\n")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def eval_kw(args, method: str) -> dict:
    if method == "rim":
        return {"num_blocks": args.num_blocks, "m": args.m}
    if method == "coconut":
        return {"n_latent": args.coconut_c * args.coconut_max_stage}
    return {}


if __name__ == "__main__":
    main()
