"""In-memory conversion of the ambitious hybrid's training tensors to the served (HF export) names, for
the RL weight push to vLLM (``--rl-vllm-weight-converter oellm_autoexp.hf_export.inmemory:AmbitiousConverter``,
Megatron ``megatron/rl/vllm/weight_sync.py``).

The trainer gathers its model one layer group at a time in the ``fsdp_dtensor`` checkpoint layout (the
names :func:`fsdp_dtensor.iter_layers` yields from a checkpoint) and hands each group to
:meth:`AmbitiousConverter.convert`, which runs the exporter's own ``convert_nonlayer`` / ``convert_layer``.
So a push carries exactly the tensors an HF export of the same weights would, with three differences:

- the Engram tables are skipped (frozen in RL; the servers keep them in host memory and refuse them);
- the routed-expert stacks are built on the GPU the tensors are on (the exporter stacks on the host);
- an inserted V layer's residual gate rho travels as a tensor ``model.layers.<i>.v_res_gate`` (the export
  writes it into config.json, which a running server cannot re-read; the vLLM model keeps it in a buffer).

The Megatron arguments stand in for the run's resolved config (``megatron_args``): the exporter reads
model hyper-parameters by their argument names.
"""

from __future__ import annotations

import contextlib
import re
from typing import Iterable

import torch

from . import export_ambitious as ea

_TABLE = re.compile(r"^(decoder\.layers\.\d+|mtp\.layers\.\d+\.mtp_model_layer\.layers\.\d+)\.table$")


def _routed_experts_on_device(t: dict, p: str, cast: torch.dtype, expert_dtype: str) -> dict[str, torch.Tensor]:
    """export_ambitious.routed_experts with the stacks on the experts' own device."""
    fc1 = p + "mlp.experts.linear_fc1.weight"
    gates, ups = ea._expert_ids(t, fc1, "_w"), ea._expert_ids(t, fc1, "_v")
    downs = ea._expert_ids(t, p + "mlp.experts.linear_fc2.weight")
    if not len(gates) == len(ups) == len(downs):
        raise KeyError(f"{p}: {len(gates)} / {len(ups)} / {len(downs)} expert gate / up / down weights")
    parts = {
        "gate_up_proj": [lambda g=g, u=u: torch.cat([t.pop(g), t.pop(u)], dim=0) for g, u in zip(gates, ups)],
        "down_proj": [lambda d=d: t.pop(d) for d in downs],
    }
    out = {}
    for n, fetch in parts.items():
        for e, f in enumerate(fetch):
            w = f().to(cast)
            pieces = {n: w} if expert_dtype != "fp8" else dict(zip((n, n + "_scale"), ea.fp8_tiles(w)))
            for k, v in pieces.items():
                if e == 0:
                    out[k] = torch.empty((len(fetch), *v.shape), dtype=v.dtype, device=v.device)
                out[k][e] = v
    return out


@contextlib.contextmanager
def _experts_on_device():
    saved = ea.routed_experts
    ea.routed_experts = _routed_experts_on_device
    try:
        yield
    finally:
        ea.routed_experts = saved


class AmbitiousConverter:
    """Training tensors (checkpoint names) -> the served model's tensors, one layer group at a time."""

    def __init__(self, args, dtype: str = "bf16") -> None:
        self.args = args
        self.m = {k: v for k, v in vars(args).items()}
        self.cast = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.expert_dtype = getattr(args, "rl_vllm_expert_dtype", "bf16") or "bf16"
        self.cfg: dict | None = None

    @staticmethod
    def skip(name: str) -> bool:
        """Training tensors never gathered: the Engram tables (frozen, host memory on the servers)."""
        return bool(_TABLE.match(name))

    def _config(self, vocab: int, keys: Iterable[str]) -> dict:
        cfg = ea.export_hf_config(self.m, vocab, "bf16", "bf16", self.expert_dtype)
        cfg["kv_share_input_norm"] = ea.kv_share_input_norm(set(keys), cfg)
        return cfg

    def convert(self, group: int | None, tensors: dict[str, torch.Tensor],
                keys: Iterable[str] | None = None) -> list[tuple[str, torch.Tensor]]:
        out: list[tuple[str, torch.Tensor]] = []

        def add(name: str, tensor: torch.Tensor) -> None:
            out.append((name, tensor))

        t = dict(tensors)
        self.m["_ckpt_iteration"] = getattr(self.args, "curr_iteration", None)
        if group is None:
            if self.cfg is None:
                self.cfg = self._config(t["embedding.word_embeddings.weight"].shape[0],
                                        keys if keys is not None else t.keys())
            ea.convert_nonlayer(t, self.cfg, add, self.cast)
            return out
        if self.cfg is None:
            raise RuntimeError("the non-layer group (embedding) must come first")
        if group == "mtp":  # the MTP head -> the vLLM drafter's mtp.* names (export_ambitious.convert_mtp)
            with _experts_on_device():
                ea.convert_mtp(t, dict(self.cfg), self.m, add, self.cast, self.cast, self.expert_dtype,
                               table=False)
            return out
        # convert_layer records a V layer's rho in cfg and refuses a changed value; RL may
        # train it, so start each layer from no record and ship rho as a tensor instead
        self.cfg["kv_share_res_gate"] = {}
        with _experts_on_device():
            ea.convert_layer(group, t, self.cfg, self.m, add, self.cast, self.cast, self.expert_dtype,
                             table=False)
        rho = self.cfg["kv_share_res_gate"].get(str(group))
        if rho is not None:
            dev = out[0][1].device if out else "cpu"
            add(f"model.layers.{group}.v_res_gate", torch.tensor(float(rho), dtype=torch.float32, device=dev))
        return out
