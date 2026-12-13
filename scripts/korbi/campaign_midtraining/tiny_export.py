"""A reduced random-weight oellm_ambitious export (experiment 013's tiny_model: FP8 experts, Engram, CKDA) for
checking export-level tools end to end:  python tiny_export.py <dir> [block types, comma separated]"""

import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiment" / "013_hf_prefill_speed" / "scripts"))
from tiny_model import build  # noqa: E402

out = Path(sys.argv[1])
kinds = (sys.argv[2] if len(sys.argv) > 2 else "attention,moe,engram,ckda,moe,ckda,moe,attention,moe,ckda,moe").split(",")
model, _ = build(kinds, device="cpu", num_experts=32, moe_intermediate_size=256)
shutil.rmtree(out, ignore_errors=True)
model.save_pretrained(out)
pkg = ROOT / "experiment" / "013_hf_prefill_speed" / "scripts" / ".pkg" / "amb013"
for f in pkg.glob("*.py"):
    if f.name != "__init__.py":
        shutil.copy(f, out / f.name)
cfg = json.loads((out / "config.json").read_text())
cfg["auto_map"] = {"AutoConfig": "configuration_oellm_ambitious.OellmAmbitiousConfig",
                   "AutoModelForCausalLM": "modeling_oellm_ambitious.OellmAmbitiousForCausalLM"}
(out / "config.json").write_text(json.dumps(cfg, indent=1))
if not (out / "model.safetensors.index.json").exists():  # one shard: write the index the tools read
    from safetensors import safe_open

    with safe_open(str(out / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in keys}}))
print("tiny export", out, kinds)
