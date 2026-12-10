"""Frozen HF causal LM + LoRA + trainable embeddings for new special tokens (no peft dependency).

* The base model (all weights, including every existing token embedding and the LM head) is frozen.
* LoRA adapters (fp32 master weights) on the attention projections named in ``targets`` (RiM: q_proj, v_proj,
  rank 128).
* ``num_new`` new token embeddings (fp32, trainable) live in a separate table: id ``V + i`` maps to row ``i``.
  They are never predicted (labels are always base-vocabulary tokens), so the LM head is untouched.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        a = self.lora_a.to(x.dtype)
        b = self.lora_b.to(x.dtype)
        return y + (self.dropout(x) @ a.t() @ b.t()) * self.scale


def apply_lora(model: nn.Module, targets: tuple[str, ...], r: int, alpha: float, dropout: float) -> list[LoRALinear]:
    found = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r, alpha, dropout)
                setattr(mod, child_name, lora)
                found.append(lora)
    if not found:
        raise ValueError(f"no LoRA targets {targets} found")
    return found


class LatentLM(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        num_new: int = 5,
        lora_r: int = 128,
        lora_alpha: float = 128.0,
        lora_dropout: float = 0.0,
        targets: tuple[str, ...] = ("q_proj", "v_proj"),
        seed: int = 0,
    ):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.loras = apply_lora(base, targets, lora_r, lora_alpha, lora_dropout) if lora_r > 0 else []
        emb = base.get_input_embeddings().weight
        self.vocab = emb.shape[0]
        g = torch.Generator().manual_seed(seed)
        mean = emb.float().mean(0).cpu()
        std = emb.float().std(0).mean().item()
        init = mean[None] + 0.1 * std * torch.randn(num_new, emb.shape[1], generator=g)
        self.new_emb = nn.Parameter(init.to(emb.device))

    # ---------------------------------------------------------------- helpers
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state: dict[str, torch.Tensor]) -> None:
        own = dict(self.named_parameters())
        for n, t in state.items():
            own[n].data.copy_(t.to(own[n].device, own[n].dtype))

    def set_dropout(self, lora_dropout: float, attn_dropout: float = 0.0) -> None:
        for lo in self.loras:
            lo.dropout.p = lora_dropout
        for mod in self.base.modules():
            if hasattr(mod, "attention_dropout") and isinstance(mod.attention_dropout, float):
                mod.attention_dropout = attn_dropout

    @property
    def dtype(self) -> torch.dtype:
        return self.base.get_input_embeddings().weight.dtype

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        base = self.base.get_input_embeddings()
        new = ids >= self.vocab
        e = base(ids.clamp(max=self.vocab - 1))
        if new.any():
            ne = self.new_emb[(ids - self.vocab).clamp(min=0)].to(e.dtype)
            e = torch.where(new[..., None], ne, e)
        return e

    def hidden(self, embeds, position_ids=None, attention_mask=None, past_key_values=None, use_cache=False):
        """Final-norm hidden states of the decoder (and the cache)."""
        out = self.base.model(
            inputs_embeds=embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return out.last_hidden_state, out.past_key_values

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.base.lm_head(h)

    # ---------------------------------------------------------------- packed training forward
    def packed_loss(self, batch: dict[str, torch.Tensor], denom: float) -> tuple[torch.Tensor, dict]:
        """Weighted CE of a packed batch (layout.collate), summed and divided by ``denom`` (the total label
        weight of the global batch, so gradient accumulation gives the exact weighted mean)."""
        ids = batch["ids"]
        emb = self.embed(ids)
        if batch.get("causal", False):
            am = batch["valid"].long()  # plain causal + right padding: let HF build the mask
        else:
            am = torch.zeros(batch["mask"].shape, dtype=emb.dtype, device=ids.device)
            am.masked_fill_(~batch["mask"], torch.finfo(emb.dtype).min)
        h, _ = self.hidden(emb, position_ids=batch["pos"], attention_mask=am)
        sel = batch["labels"] != -100
        logits = self.logits(h[sel]).float()
        ce = F.cross_entropy(logits, batch["labels"][sel], reduction="none")
        w = batch["weights"][sel]
        loss = (ce * w).sum() / denom
        with torch.no_grad():
            stats = {"ce_sum": float((ce * w).sum()), "w_sum": float(w.sum()), "tokens": int(sel.sum())}
        return loss, stats
