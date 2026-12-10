"""Train + evaluate ATF-lite (see atf.py) on one GPU: step VAE -> encode all steps -> latent reasoner -> eval.

Resumable per phase: <out>/ae.pt (VAE + AE LoRA), <out>/z.pt (normalised step latents), <out>/ckpt/last.pt
(reasoner, step), <out>/final.pt, <out>/eval.json, <out>/DONE.

  python -m oellm_autoexp.latent.atf_train --model <hf dir> --data <data dir> --out <dir> [--atf-head flow|mse]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .atf import LatentHeads, StepVAE, decode_latents, reason_generate, reason_loss, reason_sample
from .data import PieceTokenizer, answers_match, extract_boxed, load_problems
from .decode import stop_token_ids
from .train import data_paths, load_model, lr_at, save_atomic


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--atf-head", default="flow", choices=["flow", "mse"])
    p.add_argument("--dz", type=int, default=64)
    p.add_argument("--regs", type=int, default=2)
    p.add_argument("--beta", type=float, default=1e-3)
    p.add_argument("--ae-epochs", type=float, default=1.0, help="epochs over all training steps")
    p.add_argument("--ae-batch", type=int, default=256)
    p.add_argument("--epochs", type=float, default=3.0, help="reasoner epochs")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--micro", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.04)
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=float, default=128.0)
    p.add_argument("--targets", default="q_proj,v_proj")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every-min", type=float, default=15.0)
    p.add_argument("--time-budget", type=float, default=0.0)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--lat-n", type=int, default=100)
    return p.parse_args(argv)


def reset_lora(model):
    for lo in model.loras:
        torch.nn.init.kaiming_uniform_(lo.lora_a, a=math.sqrt(5))
        torch.nn.init.zeros_(lo.lora_b)


def lora_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}


def main(argv=None):
    a = parse_args(argv)
    a.method = "atf"
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    t0 = time.time()
    model, tok, sp = load_model(a.model, device, a)
    model.new_emb.requires_grad_(True)
    d = model.base.config.hidden_size
    bos, eos = tok.bos_token_id, tok.eos_token_id
    # new-token rows: <bot>/<eot> of Coconut are reused as <lat>/</lat>, <m> as the register placeholder
    lat, elat, reg = sp.bot, sp.eot, sp.m
    paths = data_paths(a.data)
    probs = load_problems(paths["train"], a.train_limit or None)
    pcs = PieceTokenizer(tok)(probs)
    flat_steps = [s for pc in pcs for s in pc.steps]
    offsets = [0]
    for pc in pcs:
        offsets.append(offsets[-1] + len(pc.steps))
    log = open(out / "metrics.jsonl", "a")

    def logrec(rec):
        rec["elapsed_min"] = (time.time() - t0) / 60
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def out_of_time():
        return a.time_budget and time.time() - t0 > a.time_budget

    vae = StepVAE(d, a.dz, a.regs).to(device)
    ck = out / "ckpt" / "last.pt"
    # ------------------------------------------------------------------ phase 1: step VAE
    if not (out / "ae.pt").exists():
        st = torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None
        params = [p for lo in model.loras for p in (lo.lora_a, lo.lora_b)] + list(vae.parameters())
        opt = torch.optim.AdamW([{"params": params[: 2 * len(model.loras)], "lr": a.lr},
                                 {"params": list(vae.parameters()), "lr": a.head_lr}], weight_decay=0.0)
        step = 0
        if st and st.get("phase") == "ae":
            model.load_trainable_state(st["model"])
            vae.load_state_dict(st["vae"])
            opt.load_state_dict(st["opt"])
            step = st["step"]
        spe = math.ceil(len(flat_steps) / a.ae_batch)
        total = max(1, int(a.ae_epochs * spe))
        last = time.time()
        while step < total:
            if out_of_time():
                save_atomic({"phase": "ae", "model": model.trainable_state(), "vae": vae.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
                print("time budget reached in phase ae", flush=True)
                return
            ep, bi = divmod(step, spe)
            perm = torch.randperm(len(flat_steps), generator=torch.Generator().manual_seed(a.seed * 7 + ep))
            batch = [flat_steps[i] for i in perm[bi * a.ae_batch : (bi + 1) * a.ae_batch].tolist()]
            for gr, base_lr in zip(opt.param_groups, (a.lr, a.head_lr)):
                gr["lr"] = lr_at(step, total, base_lr, a.warmup)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, stt = vae.loss(model, batch, bos, eos, device, a.beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == total:
                logrec({"phase": "ae", "step": step, "of": total, **stt})
            if time.time() - last > 60 * a.save_every_min:
                save_atomic({"phase": "ae", "model": model.trainable_state(), "vae": vae.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
                last = time.time()
        save_atomic({"vae": vae.state_dict(), "lora": lora_state(model)}, out / "ae.pt")
    ae = torch.load(out / "ae.pt", map_location="cpu", weights_only=False)
    vae.load_state_dict(ae["vae"])
    # ------------------------------------------------------------------ phase 2: encode all steps
    if not (out / "z.pt").exists():
        mus = []
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for s in range(0, len(flat_steps), 1024):
                mus.append(vae.encode(model, flat_steps[s : s + 1024], bos, device)[0].float().cpu())
        mu = torch.cat(mus)
        mean, std = mu.mean((0, 1)), mu.std((0, 1)).clamp(min=1e-4)
        save_atomic({"z": ((mu - mean) / std).half(), "mean": mean, "std": std}, out / "z.pt")
        logrec({"phase": "encode", "steps": len(flat_steps)})
    zst = torch.load(out / "z.pt", map_location="cpu", weights_only=False)
    Z, zmean, zstd = zst["z"].float(), zst["mean"], zst["std"]
    # ------------------------------------------------------------------ phase 3: latent reasoner
    heads = LatentHeads(d, a.dz, a.atf_head).to(device)
    with torch.no_grad():  # W_in(zn) = W_dec(zn * std + mean)
        heads.w_in.weight.copy_(vae.dec.weight * zstd.to(device)[None])
        heads.w_in.bias.copy_(vae.dec.bias + vae.dec.weight @ zmean.to(device))
    step = 0
    st = torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None
    lora_params = [p for lo in model.loras for p in (lo.lora_a, lo.lora_b)]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr, "weight_decay": 0.01},
                             {"params": [model.new_emb] + list(heads.parameters()), "lr": a.head_lr, "weight_decay": 0.0}])
    if st and st.get("phase") == "reason":
        model.load_trainable_state(st["model"])
        heads.load_state_dict(st["heads"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
    else:
        reset_lora(model)
    spe = math.ceil(len(pcs) / a.batch)
    total = max(1, int(a.epochs * spe))
    last = time.time()
    if not (out / "final.pt").exists():
        while step < total:
            if out_of_time():
                save_atomic({"phase": "reason", "model": model.trainable_state(), "heads": heads.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
                print("time budget reached in phase reason", flush=True)
                return
            ep, bi = divmod(step, spe)
            perm = torch.randperm(len(pcs), generator=torch.Generator().manual_seed(a.seed * 11 + ep))
            idx = perm[bi * a.batch : (bi + 1) * a.batch].tolist()
            for gr, base_lr in zip(opt.param_groups, (a.lr, a.head_lr)):
                gr["lr"] = lr_at(step, total, base_lr, a.warmup)
            agg = {}
            for s in range(0, len(idx), a.micro):
                samples = [reason_sample(pcs[i], Z[offsets[i] : offsets[i + 1]].view(-1, a.regs, a.dz), lat, elat, reg) for i in idx[s : s + a.micro]]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, stt = reason_loss(model, heads, samples, eos, device)
                (loss * len(samples) / len(idx)).backward()
                for k, v in stt.items():
                    agg[k] = agg.get(k, 0.0) + v * len(samples) / len(idx)
            torch.nn.utils.clip_grad_norm_(lora_params + [model.new_emb] + list(heads.parameters()), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == total:
                logrec({"phase": "reason", "step": step, "of": total, **agg})
            if time.time() - last > 60 * a.save_every_min:
                save_atomic({"phase": "reason", "model": model.trainable_state(), "heads": heads.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
                last = time.time()
        save_atomic({"model": model.trainable_state(), "heads": heads.state_dict()}, out / "final.pt")
    fin = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    model.load_trainable_state(fin["model"])
    heads.load_state_dict(fin["heads"])
    # ------------------------------------------------------------------ eval
    model.eval()
    stops = set(stop_token_ids(tok).tolist())
    pt = PieceTokenizer(tok)
    res = {"method": f"atf_{a.atf_head}"}
    keep = []
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for split in ("test", "hard"):
        ps = load_problems(paths[split], a.eval_limit or None)
        ok, nsteps, times = [], [], []
        for i, (p, pc) in enumerate(zip(ps, pt(ps))):
            sync()
            ts = time.perf_counter()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ids, n, zs = reason_generate(model, heads, pc, lat, elat, a.regs, stops, device)
            sync()
            times.append(time.perf_counter() - ts)
            txt = tok.decode(ids)
            ok.append(answers_match(extract_boxed("\\boxed{" + txt), p.answer))
            nsteps.append(n)
            if split == "test" and i < 10:
                keep.append((p, txt, zs))
        res[f"{split}_acc"] = sum(ok) / len(ok)
        res[f"{split}_n"] = len(ok)
        res[f"{split}_latent_steps"] = sum(nsteps) / len(nsteps)
        if split == "test":
            res["latency"] = {"latency_ms": 1e3 * sum(times) / len(times), "latent_steps": sum(nsteps) / len(nsteps)}
    # what the generated latents say: decode them with the AE decoder (AE LoRA swapped in)
    reason_lora = lora_state(model)
    model.load_trainable_state(ae["lora"])
    samples = []
    for p, txt, zs in keep:
        dec = []
        if zs is not None:
            zz = zs.view(-1, a.regs, a.dz).float().cpu() * zstd + zmean
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                dec = [tok.decode(decode_latents(model, vae, z.to(device), eos, stops, device)) for z in zz]
        samples.append({"q": p.question, "gold": p.answer, "answer": txt, "decoded_latent_steps": dec, "gold_steps": p.steps})
    model.load_trainable_state(reason_lora)
    res["test_samples"] = samples
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "test_samples"}), flush=True)
    (out / "DONE").write_text(f"{time.time() - t0:.0f} s\n")


if __name__ == "__main__":
    main()
