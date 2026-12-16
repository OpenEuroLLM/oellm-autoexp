#!/usr/bin/env python3
"""Hot-swap a DSpark / DFlash drafter into running vLLM servers (vllm_server.sh, VLLM_SERVER_DEV_MODE, weight transfer
backend ``oellm_disk``) without a restart: the drafter's tensors travel as ``dspark.<checkpoint name>`` through one
weight-update session (the fork's oellm engine routes them to the drafter's in-place refit; the target is untouched).

    push     python push_drafter.py push --url http://h1:8300 --url http://h2:8300 --drafter <dspark dir> \
                 --sync-dir /gpfs/.../drafter_sync [--version v3]
    measure  python push_drafter.py measure --url ... --prompts prompts.json [--max-tokens 128]
             greedy completions of token-id prompts, the spec-decode counters before / after (one JSON line
             DRAFTER_MEASURE: drafts, accepted, mean accepted length, per position, the output token ids' hash)

In RL the policy refit (Megatron -> servers) never carries drafter tensors for a post-hoc drafter; a re-trained
drafter (dspark_train.py on recent rollouts) is pushed with this between steps (servers paused).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drafter_gen import accept_stats, served_model, spec_counters  # noqa: E402

PREFIX = "dspark."


def post(url: str, path: str, body: dict | None = None, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    return json.loads(data) if data else {}


def write_payload(drafter: str, sync_dir: str, version: str) -> tuple[str, str]:
    """The drafter's safetensors with prefixed names, in a directory every server can read."""
    from safetensors.torch import load_file, save_file

    sd = load_file(os.path.join(drafter, "model.safetensors"))
    out = Path(sync_dir) / f"dspark_{version}"
    out.mkdir(parents=True, exist_ok=True)
    name = "drafter-00000.safetensors"
    save_file({PREFIX + k: v.contiguous() for k, v in sd.items()}, str(out / name))
    return str(out), name


def cmd_push(a) -> int:
    version = a.version or time.strftime("dspark-%Y%m%d-%H%M%S")
    path, name = write_payload(a.drafter, a.sync_dir, version)
    t0 = time.time()

    def one(url: str) -> None:
        post(url, "/pause?mode=wait")
        try:
            post(url, "/start_weight_update")
            post(url, "/update_weights", {"update_info": {"path": path, "files": [name]}})
            post(url, "/finish_weight_update", {"weight_version": version})
        finally:
            post(url, "/resume")

    with ThreadPoolExecutor(len(a.url)) as ex:
        list(ex.map(one, a.url))
    print("DRAFTER_PUSH " + json.dumps({"servers": len(a.url), "drafter": a.drafter, "version": version,
                                        "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0


def cmd_measure(a) -> int:
    prompts = json.load(open(a.prompts))[: a.num_prompts]
    url = a.url[0]
    model = served_model(url)
    before = spec_counters(url)
    outs: list[list[int]] = [[] for _ in prompts]

    def one(i: int) -> None:
        body = {"model": model, "prompt": [int(x) for x in prompts[i]], "max_tokens": a.max_tokens,
                "temperature": a.temperature, "return_token_ids": True, "ignore_eos": True}
        if a.temperature > 0:
            body["seed"] = 1000 + i
        req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            outs[i] = json.loads(r.read())["choices"][0].get("token_ids") or []

    if a.serial:
        for i in range(len(prompts)):
            one(i)
    else:
        with ThreadPoolExecutor(a.concurrency) as ex:
            list(ex.map(one, range(len(prompts))))
    st = accept_stats(before, spec_counters(url))
    st.update({"tag": a.tag, "prompts": len(prompts), "temperature": a.temperature,
               "outputs_sha1": hashlib.sha1(json.dumps(outs).encode()).hexdigest()[:12]})
    print("DRAFTER_MEASURE " + json.dumps(st), flush=True)
    return 0


def cmd_perturb(a) -> int:
    """A copy of a drafter checkpoint with Gaussian noise (scale x each tensor's std) on its float tensors (tests)."""
    import shutil

    import torch
    from safetensors.torch import load_file, save_file

    sd = load_file(os.path.join(a.drafter, "model.safetensors"))
    g = torch.Generator().manual_seed(a.seed)
    out = {}
    for k, v in sd.items():
        if v.is_floating_point() and v.numel() > 1:
            f = v.float()
            out[k] = (f + a.scale * f.std() * torch.randn(f.shape, generator=g)).to(v.dtype)
        else:
            out[k] = v
    os.makedirs(a.out, exist_ok=True)
    save_file(out, os.path.join(a.out, "model.safetensors"))
    shutil.copy(os.path.join(a.drafter, "config.json"), os.path.join(a.out, "config.json"))
    print(f"perturbed {len(out)} tensors -> {a.out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--url", action="append", required=True)
    p.add_argument("--drafter", required=True)
    p.add_argument("--sync-dir", required=True)
    p.add_argument("--version", default="")
    m = sub.add_parser("measure")
    m.add_argument("--url", action="append", required=True)
    m.add_argument("--prompts", required=True, help="json list of token-id prompts")
    m.add_argument("--num-prompts", type=int, default=16)
    m.add_argument("--max-tokens", type=int, default=64)
    m.add_argument("--temperature", type=float, default=0.0)
    m.add_argument("--concurrency", type=int, default=16)
    m.add_argument("--serial", action="store_true", help="one request at a time (batch-independent counters)")
    m.add_argument("--tag", default="")
    q = sub.add_parser("perturb")
    q.add_argument("--drafter", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--scale", type=float, default=0.5)
    q.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return {"push": cmd_push, "measure": cmd_measure, "perturb": cmd_perturb}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
