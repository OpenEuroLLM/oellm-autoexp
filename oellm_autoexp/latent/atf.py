"""ATF-lite: a much simplified "Next Thoughts Are Distributions" (ATF, arXiv 2609.33271).

ATF encodes 512-token reasoning chunks into registers with a frozen CR-VAE and lets the LM generate the next
thought's latents with a rectified-flow head (24 steps, CFG), with a learned stop and RL on top. Here:

* chunk = one GSM8K-Aug reasoning step;
* phase "ae": a step VAE. Encoder = the frozen base LM (LoRA off) reading [bos] + step + R register queries
  (trainable embeddings); mu / logvar heads on the register states (dz dims each). Decoder = the LM with LoRA,
  prefixed by W_dec(z) (R input embeddings), reconstructs the step. Loss CE + beta * KL;
* the encoder means of every training step are precomputed once and normalised per dimension;
* phase "reason" (fresh LoRA): question <lat> [W_in(z_1,1..R)] ... [W_in(z_T,1..R)] </lat> answer, one causal
  pass. The state before every register predicts its latent (rectified flow head, or MSE regression with
  --atf-head mse), a stop head on step boundaries decides between another step and </lat>, CE on the answer;
* inference: per step R latents sampled by 24 Euler steps from noise (temperature 0 = start at 0), fed back as
  input embeddings, until the stop head fires (at least one step, at most 13), then </lat> + forced prefix.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Pieces
from .model import LatentLM


@contextlib.contextmanager
def lora_off(model: LatentLM):
    old = [lo.scale for lo in model.loras]
    for lo in model.loras:
        lo.scale = 0.0
    try:
        yield
    finally:
        for lo, s in zip(model.loras, old):
            lo.scale = s


class StepVAE(nn.Module):
    def __init__(self, d: int, dz: int = 64, regs: int = 2, std: float = 0.02):
        super().__init__()
        self.regs, self.dz = regs, dz
        self.reg_emb = nn.Parameter(torch.randn(regs, d) * std)
        self.mu = nn.Linear(d, dz)
        self.logvar = nn.Linear(d, dz)
        self.dec = nn.Linear(dz, d)
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, -4.0)

    def encode(self, model: LatentLM, steps: list[list[int]], bos: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """[bos] + step + R register queries through the frozen base -> (mu, logvar) of shape (B, R, dz)."""
        B = len(steps)
        L = max(len(s) for s in steps) + 1 + self.regs
        ids = torch.full((B, L), bos, dtype=torch.long)
        valid = torch.zeros((B, L), dtype=torch.long)
        reg_pos = torch.zeros((B, self.regs), dtype=torch.long)
        for b, s in enumerate(steps):
            n = 1 + len(s)
            ids[b, 1:n] = torch.tensor(s)
            valid[b, : n + self.regs] = 1
            reg_pos[b] = torch.arange(n, n + self.regs)
        ids, valid, reg_pos = ids.to(device), valid.to(device), reg_pos.to(device)
        with lora_off(model):
            emb = model.embed(ids)
            ar = torch.arange(B, device=device)[:, None]
            emb = emb.index_put((ar.expand_as(reg_pos), reg_pos), self.reg_emb.to(emb.dtype).expand(B, -1, -1))
            h, _ = model.hidden(emb, position_ids=(valid.cumsum(1) - 1).clamp(min=0), attention_mask=valid)
        hr = h[ar, reg_pos].float()
        return self.mu(hr), self.logvar(hr).clamp(-10, 4)

    def loss(self, model: LatentLM, steps: list[list[int]], bos: int, eos: int, device, beta: float) -> tuple[torch.Tensor, dict]:
        mu, logvar = self.encode(model, steps, bos, device)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        B = len(steps)
        tgt = [s + [eos] for s in steps]
        L = self.regs + max(len(t) for t in tgt) - 1
        ids = torch.full((B, L), eos, dtype=torch.long)
        valid = torch.zeros((B, L), dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        for b, t in enumerate(tgt):
            ids[b, self.regs : self.regs + len(t) - 1] = torch.tensor(t[:-1])
            valid[b, : self.regs + len(t) - 1] = 1
            labels[b, self.regs - 1 : self.regs - 1 + len(t)] = torch.tensor(t)
        ids, valid, labels = ids.to(device), valid.to(device), labels.to(device)
        emb = model.embed(ids)
        emb = torch.cat([self.dec(z).to(emb.dtype), emb[:, self.regs :]], 1)
        h, _ = model.hidden(emb, position_ids=(valid.cumsum(1) - 1).clamp(min=0), attention_mask=valid)
        sel = labels != -100
        ce = F.cross_entropy(model.logits(h[sel]).float(), labels[sel])
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(-1).mean()
        return ce + beta * kl, {"recon_ce": float(ce.detach()), "kl": float(kl.detach())}


def time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t[..., None] * freqs * 1000.0
    return torch.cat([a.sin(), a.cos()], -1)


class LatentHeads(nn.Module):
    """W_in (latent -> input embedding), next-latent head (flow or MSE), stop head."""

    def __init__(self, d: int, dz: int, kind: str = "flow", hidden: int = 1024):
        super().__init__()
        self.kind, self.dz = kind, dz
        self.w_in = nn.Linear(dz, d)
        self.stop = nn.Linear(d, 1)
        if kind == "flow":
            self.net = nn.Sequential(nn.Linear(d + 2 * dz, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dz))
        else:
            self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, dz))

    def velocity(self, h, zt, t):
        return self.net(torch.cat([h, zt, time_embed(t, self.dz)], -1))

    def latent_loss(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.kind == "mse":
            return (self.net(h) - z).pow(2).mean()
        eps = torch.randn_like(z)
        t = torch.rand(z.shape[0], device=z.device)
        zt = t[:, None] * z + (1 - t[:, None]) * eps
        return (self.velocity(h, zt, t) - (z - eps)).pow(2).mean()

    @torch.no_grad()
    def sample(self, h: torch.Tensor, steps: int = 24, temperature: float = 0.0) -> torch.Tensor:
        if self.kind == "mse":
            return self.net(h)
        z = torch.randn(h.shape[0], self.dz, device=h.device) * temperature
        for i in range(steps):
            t = torch.full((h.shape[0],), i / steps, device=h.device)
            z = z + self.velocity(h, z, t) / steps
        return z


def reason_sample(pc: Pieces, z: torch.Tensor, lat: int, elat: int, reg: int) -> dict:
    """z: (T, R, dz) normalised step latents. Positions of registers, latent targets, stop labels, answer labels."""
    T, R, _ = z.shape
    ids = list(pc.q) + [lat]
    reg_pos, stop_pos, stop_lab = [], [], []
    for t in range(T):
        stop_pos.append(len(ids) - 1)
        stop_lab.append(0.0)
        for _ in range(R):
            reg_pos.append(len(ids))
            ids.append(reg)
    stop_pos.append(len(ids) - 1)
    stop_lab.append(1.0)
    ans_start = len(ids)
    tgt = [elat] + pc.prefix + pc.answer
    ids += tgt
    labels = [-100] * len(ids)
    for i in range(ans_start, len(ids) - 1):
        labels[i] = ids[i + 1]
    return {"ids": ids, "labels": labels, "reg_pos": reg_pos, "z": z.reshape(T * R, -1), "stop_pos": stop_pos, "stop_lab": stop_lab}


def reason_loss(model: LatentLM, heads: LatentHeads, samples: list[dict], pad: int, device, lam_flow=1.0, lam_stop=1.0):
    B = len(samples)
    L = max(len(s["ids"]) for s in samples)
    ids = torch.full((B, L), pad, dtype=torch.long)
    valid = torch.zeros((B, L), dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    rb, rp, zs, sb, spos, slab = [], [], [], [], [], []
    for b, s in enumerate(samples):
        n = len(s["ids"])
        ids[b, :n] = torch.tensor(s["ids"])
        valid[b, :n] = 1
        labels[b, :n] = torch.tensor(s["labels"])
        rb += [b] * len(s["reg_pos"])
        rp += s["reg_pos"]
        zs.append(s["z"])
        sb += [b] * len(s["stop_pos"])
        spos += s["stop_pos"]
        slab += s["stop_lab"]
    ids, valid, labels = ids.to(device), valid.to(device), labels.to(device)
    rb, rp = torch.tensor(rb, device=device), torch.tensor(rp, device=device)
    z = torch.cat(zs).to(device).float()
    emb = model.embed(ids)
    emb = emb.index_put((rb, rp), heads.w_in(z).to(emb.dtype))
    h, _ = model.hidden(emb, position_ids=torch.arange(L, device=device)[None].expand(B, -1), attention_mask=valid)
    sel = labels != -100
    ce = F.cross_entropy(model.logits(h[sel]).float(), labels[sel])
    lat = heads.latent_loss(h[rb, rp - 1].float(), z)
    sb, spos = torch.tensor(sb, device=device), torch.tensor(spos, device=device)
    stop = F.binary_cross_entropy_with_logits(heads.stop(h[sb, spos].float()).squeeze(-1), torch.tensor(slab, device=device))
    loss = ce + lam_flow * lat + lam_stop * stop
    return loss, {"ce": float(ce.detach()), "latent": float(lat.detach()), "stop": float(stop.detach())}


@torch.no_grad()
def reason_generate(model: LatentLM, heads: LatentHeads, pc: Pieces, lat: int, elat: int, regs: int, stop_ids: set,
                    device, max_steps: int = 13, max_new: int = 24, flow_steps: int = 24, temperature: float = 0.0):
    """Batch-1 latent reasoning + answer decoding. Returns (answer token ids, number of latent steps, latents)."""
    from transformers import DynamicCache

    ids = torch.tensor([list(pc.q) + [lat]], device=device)
    h, cache = model.hidden(model.embed(ids), position_ids=torch.arange(ids.shape[1], device=device)[None],
                            past_key_values=DynamicCache(), use_cache=True)
    pos = ids.shape[1]
    h = h[:, -1]
    n = 0
    zs = []
    while n < max_steps and (n == 0 or torch.sigmoid(heads.stop(h.float())).item() < 0.5):
        for _ in range(regs):
            z = heads.sample(h.float(), flow_steps, temperature)
            zs.append(z[0])
            e = heads.w_in(z).to(model.dtype)[:, None]
            h, cache = model.hidden(e, position_ids=torch.tensor([[pos]], device=device), past_key_values=cache, use_cache=True)
            h = h[:, -1]
            pos += 1
        n += 1
    tail = torch.tensor([[elat] + list(pc.prefix)], device=device)
    h, cache = model.hidden(model.embed(tail), position_ids=pos + torch.arange(tail.shape[1], device=device)[None],
                            past_key_values=cache, use_cache=True)
    pos += tail.shape[1]
    out = []
    for _ in range(max_new):
        tok = int(model.logits(h[:, -1]).argmax(-1))
        out.append(tok)
        if tok in stop_ids:
            break
        h, cache = model.hidden(model.embed(torch.tensor([[tok]], device=device)), position_ids=torch.tensor([[pos]], device=device),
                                past_key_values=cache, use_cache=True)
        pos += 1
    return out, n, (torch.stack(zs) if zs else None)


@torch.no_grad()
def decode_latents(model: LatentLM, vae: StepVAE, z: torch.Tensor, eos: int, stop_ids: set, device, max_new: int = 24) -> list[int]:
    """Greedy text of one step's (unnormalised) latents z (R, dz) through the VAE decoder (needs the AE LoRA)."""
    from transformers import DynamicCache

    e = vae.dec(z.float())[None].to(model.dtype)
    h, cache = model.hidden(e, position_ids=torch.arange(e.shape[1], device=device)[None], past_key_values=DynamicCache(), use_cache=True)
    pos, out = e.shape[1], []
    for _ in range(max_new):
        tok = int(model.logits(h[:, -1]).argmax(-1))
        if tok == eos:
            break
        out.append(tok)
        h, cache = model.hidden(model.embed(torch.tensor([[tok]], device=device)), position_ids=torch.tensor([[pos]], device=device),
                                past_key_values=cache, use_cache=True)
        pos += 1
    return out
