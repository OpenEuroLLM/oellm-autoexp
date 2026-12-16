#!/usr/bin/env python3
"""Pool-step driver of the DSpark drafter pipeline (docs/nucleus_hybrid_posttraining/drafter.md, part II).

One stage per pool run, every node of the step runs this script (one task per node):

  gen    per node: the target (vllm_server.sh, tuned decode defaults, DP4 x EP4) + drafter_gen.py on shard
         <node rank>/<nodes> of the prompt mix -> <work>/gen/<tag>_r<rank>.jsonl (append-only, resumable)
  train  node 0: the target as an ``extract_hidden_states`` server (hidden states of each training sequence into
         /dev/shm, prefill only) + ``torchrun dspark_train.py`` on the same 4 GPUs -> <work>/train/<name>/
  eval   node 0: arm "dspark" (the target + the drafter, method dspark) then arm "none": drafter_gen.py --measure
         (acceptance at the eval temperatures on held-out prompts) and bench_client.py (speed at C = levels)
         -> <work>/eval/<name>/{dspark,none}_*.json and a summary line DRAFTER_EVAL
  tiny   one node, GPUs 0 / 1: the same train + vLLM-serve path on a tiny export (end-to-end check)

Main-run safety (synthgen_mn5.md §1, the code of scripts/posttrain/traces/synthgen_run.py): the step's nodes must all
be excluded nodes of the pool / host (else exit 0 before starting anything); a waiting run of priority >= 100, a
stop / preempt marker or a host control marker ends the stage gracefully (the trainer saves first); all our
processes are terminated and our /dev/shm files removed on exit.

    python drafter_run.py --stage gen --config config/posttrain/drafter/dspark_v1.yaml --work W --model <export>
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("REPO") or HERE.parents[2])
sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
import synthgen_run as sg  # noqa: E402  (guard / yield / cleanup; imports pool_teacher)

pt = sg.pt
STOP = sg.STOP
SETUP = "scripts/korbi/vllm/setup_vllm_uv.sh"


def log(msg: str) -> None:
    print(f"[drafter_run] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ processes
def image_argv(cmd: list[str], python: bool) -> list[str]:
    """Run cmd inside the training image from the snapshot root; python=True: cmd[0] is replaced by $INFER_PY."""
    inner = f'cd {shlex.quote(str(ROOT))} && source {SETUP} >/dev/null && exec ' + (
        '"$INFER_PY" "$@"' if python else '"$@"')
    sing = pt.pick_singularity() or "singularity"
    return [sing, "exec", "--nv", "-B", "/gpfs", str(pt.SIF), "bash", "-c", inner, "bash",
            *(cmd[1:] if python else cmd)]


PROCS: list[subprocess.Popen] = []
# the model switches vllm_server.sh sets (graph-safe mHC / Engram paths): for the offline LLM checks
SERVE_ENV = {"OELLM_MHC_IMPL": "triton", "OELLM_LOCAL_EXPERT_LOAD": "1", "OELLM_ENGRAM_DECODE_IMPL": "batched",
             "OELLM_FUSION_IMPL": "triton", "OELLM_ENGRAM_TABLES": "uva", "OELLM_DECODE_KERNELS": "triton",
             "OELLM_DECODE_GRAPHS": "0"}


def spawn(cmd: list[str], logf: Path, env: dict | None = None, python: bool = False) -> subprocess.Popen:
    logf.parent.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ)
    e.update({k: str(v) for k, v in (env or {}).items()})
    p = subprocess.Popen(image_argv(cmd, python), env=e, stdout=open(logf, "ab"), stderr=subprocess.STDOUT,
                         start_new_session=True, cwd=str(ROOT))
    PROCS.append(p)
    log(f"started pid {p.pid}: {shlex.join(cmd)[:300]} > {logf}")
    return p


def wait_server(url: str, proc: subprocess.Popen, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as r:
                if r.status == 200:
                    log(f"server up after {time.time() - t0:.0f} s")
                    return True
        except OSError:
            pass
        if STOP.is_set() or proc.poll() is not None:
            log(f"server not up (stop={STOP.is_set()}, rc={proc.poll()})")
            return False
        time.sleep(10)
    return False


def stop_procs(grace: float = 60) -> None:
    live = [p for p in PROCS if p.poll() is None]
    if live:
        sg.terminate(live, grace=grace)


def server(model: str, port: int, env: dict, extra: list[str], logf: Path) -> subprocess.Popen:
    return spawn(["bash", "scripts/posttrain/rl/vllm_server.sh", model, str(port), *extra], logf, env)


# ------------------------------------------------------------------------------------------------ stages
def load_cfg(path: str) -> dict:
    import yaml

    return yaml.safe_load(open(path)) or {}


def extraction_args(cfg: dict, model: str, shm: str) -> list[str]:
    """extract_hidden_states: aux ids = target_layer_ids + 1 (DFlash convention) and the final layer's output."""
    tcfg = json.load(open(os.path.join(model, "config.json")))
    n_layers = int(tcfg.get("num_hidden_layers") or len(tcfg["block_types"]))
    bad = [j for j in cfg["arch"]["target_layer_ids"] if not 0 <= j < n_layers]
    if bad:
        raise SystemExit(f"target_layer_ids {bad} outside the target's {n_layers} layers")
    ids = sorted({j + 1 for j in cfg["arch"]["target_layer_ids"]} | {n_layers})
    spec = {"method": "extract_hidden_states", "num_speculative_tokens": 1,
            "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": ids}}}
    kv = {"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer",
          "kv_connector_extra_config": {"shared_storage_path": shm}}
    return ["--speculative-config", json.dumps(spec, separators=(",", ":")),
            "--kv-transfer-config", json.dumps(kv, separators=(",", ":"))]


def spec_args(drafter: str, k: int, extra: dict) -> list[str]:
    spec = {"method": "dspark", "model": drafter, "num_speculative_tokens": k, **extra}
    return ["--speculative-config", json.dumps(spec, separators=(",", ":"))]


def stage_gen(a, cfg: dict, nodes: list[str], rank: int, deadline: float) -> int:
    sv = cfg["serve"]
    port = int(sv.get("port", 8300))
    tag = a.tag or "gen"
    out = Path(a.work) / "gen" / f"{tag}_r{rank}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    logs = Path(a.work) / "logs" / f"{tag}_{a.rid}_r{rank}"
    srv = server(a.model, port, sv.get("gen_env", {}), shlex.split(sv.get("gen_extra", "")), logs / "server.log")
    url = f"http://127.0.0.1:{port}"
    if not wait_server(url, srv, sv.get("wait_s", 3600)):
        return 0 if STOP.is_set() else 3
    secs = max(60, deadline - time.time())
    cli = spawn(["python", str(HERE / "drafter_gen.py"), "--config", a.config, "--url", url, "--tokenizer", a.model,
                 "--out", str(out), "--shard", f"{rank}/{len(nodes)}", "--seconds", str(int(secs))],
                logs / "client.log", python=True)
    while cli.poll() is None and not STOP.is_set() and time.time() < deadline + 900:
        STOP.wait(15)
    return 0


def stage_train(a, cfg: dict, nodes: list[str], rank: int, deadline: float, tiny: bool = False) -> int:
    if rank > 0:
        log("train runs on node 0 only")
        return 0
    sv = cfg["serve"]
    port = int(sv.get("port", 8300))
    shm = f"/dev/shm/dspark_hs_{a.rid or os.getpid()}"
    os.makedirs(shm, exist_ok=True)
    name = a.tag or "dspark"
    out = Path(a.work) / "train" / name
    logs = Path(a.work) / "logs" / f"{name}_{a.rid}"
    env = dict(sv.get("train_env", {}))
    if tiny:
        env.update({"CUDA_VISIBLE_DEVICES": "0", "RL_VLLM_DP": "1"})
    srv = server(a.model, port, env, extraction_args(cfg, a.model, shm) + shlex.split(sv.get("train_extra", "")),
                 logs / "server.log")
    url = f"http://127.0.0.1:{port}"
    try:
        if not wait_server(url, srv, sv.get("wait_s", 3600)):
            return 0 if STOP.is_set() else 3
        minutes = max(1.0, (deadline - time.time()) / 60 - 5)
        nproc = 1 if tiny else int(sv.get("train_procs", 4))
        tenv = {"OMP_NUM_THREADS": "8"}
        if tiny:
            tenv["CUDA_VISIBLE_DEVICES"] = "1"
        sets = [f"data.server_url={url}", f"target.model={a.model}", f"train.minutes={minutes:.1f}"] + a.set
        tr = spawn(["python", "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}",
                    str(HERE / "dspark_train.py"), "--config", a.config, "--out", str(out), "--set", *sets],
                   logs / "train.log", tenv, python=True)
        while tr.poll() is None and not STOP.is_set():
            if srv.poll() is not None:
                log(f"feature server died (rc {srv.returncode})")
                break
            STOP.wait(15)
        if tr.poll() is None:  # yield / signal: the trainer saves on SIGTERM
            os.killpg(tr.pid, signal.SIGTERM)
            for _ in range(60):
                if tr.poll() is not None:
                    break
                time.sleep(5)
        log(f"trainer rc {tr.poll()}")
        return 0 if STOP.is_set() else int(tr.poll() or 0)
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def stage_eval(a, cfg: dict, nodes: list[str], rank: int, deadline: float) -> int:
    if rank > 0:
        return 0
    sv, ev = cfg["serve"], cfg.get("eval", {})
    port = int(sv.get("port", 8300))
    name = a.tag or "eval"
    out = Path(a.work) / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    logs = Path(a.work) / "logs" / f"{name}_{a.rid}"
    url = f"http://127.0.0.1:{port}"
    summary: dict = {"drafter": a.drafter, "model": a.model, "nodes": nodes, "rid": a.rid}
    arms = []
    if a.drafter:  # eval.arms: [{name, k, spec: {draft_sample_method, rejection_sample_method, ...}}]
        for arm in ev.get("arms") or [{"name": "dspark"}]:
            arms.append((arm["name"], spec_args(a.drafter, int(arm.get("k", cfg["arch"]["block_size"])),
                                                arm.get("spec", {}))))
    if ev.get("baseline", True):
        arms.append(("none", []))
    for arm, extra in arms:
        if STOP.is_set():
            break
        srv = server(a.model, port, sv.get("eval_env", {}), extra + shlex.split(sv.get("eval_extra", "")),
                     logs / f"server_{arm}.log")
        try:
            if not wait_server(url, srv, sv.get("wait_s", 3600)):
                summary[arm] = {"error": "server not up"}
                continue
            res: dict = {}
            if arm != "none" or ev.get("measure_baseline", False):
                cli = spawn(["python", str(HERE / "drafter_gen.py"), "--config", a.config, "--url", url,
                             "--tokenizer", a.model, "--measure", "--out", str(out / f"{arm}_accept.json")],
                            logs / f"measure_{arm}.log", python=True)
                while cli.poll() is None and not STOP.is_set():
                    STOP.wait(10)
                if (out / f"{arm}_accept.json").exists():
                    res["accept"] = json.load(open(out / f"{arm}_accept.json"))["temperatures"]
            for t in ev.get("bench_temperatures", [0.6, 1.0]):
                if STOP.is_set():
                    break
                bj = out / f"{arm}_bench_T{t}.json"
                cli = spawn(["python", "scripts/posttrain/infer/bench_client.py", "--url", url, "--tokenizer", a.model,
                             "--levels", str(ev.get("levels", "1,32,128")), "--max-tokens",
                             str(ev.get("max_tokens", 512)), "--temperature", str(t), "--unseeded", "--out", str(bj)],
                            logs / f"bench_{arm}_T{t}.log", python=True)
                while cli.poll() is None and not STOP.is_set():
                    STOP.wait(10)
                if bj.exists():
                    res[f"bench_T{t}"] = json.load(open(bj))
            summary[arm] = res
        finally:
            stop_procs()
            time.sleep(20)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log("DRAFTER_EVAL " + json.dumps({k: (v if k in ("drafter", "rid") else "...") for k, v in summary.items()}))
    return 0


def stage_tiny(a, cfg: dict, nodes: list[str], rank: int, deadline: float) -> int:
    """Train on the tiny export (server GPU 0, trainer GPU 1), then vLLM none vs dspark with spec_decode_check.py."""
    t = cfg.get("tiny", {})
    name = a.tag or "dspark"
    drafter = Path(a.work) / "train" / name / "dspark_latest"
    if not (t.get("reuse_drafter") and (drafter / "model.safetensors").exists()):
        rc = stage_train(a, cfg, nodes, rank, min(deadline, time.time() + 60 * float(t.get("train_minutes", 12))),
                         tiny=True)
        stop_procs()
        if rc or STOP.is_set():
            return rc
    logs = Path(a.work) / "logs" / f"{name}_{a.rid}"
    run = ["python", "scripts/posttrain/infer/spec_decode_check.py", "run", "--model", a.model,
           "--prompts-file", t["prompts"], "--num-prompts", str(t.get("num_prompts", 48)), "--max-tokens",
           str(t.get("max_tokens", 128)), "--max-num-seqs", "16", "--max-batched", "2048", "--gpu-mem", "0.3",
           "--sampled", *shlex.split(t.get("check_extra", ""))]
    env = {"CUDA_VISIBLE_DEVICES": "0", **SERVE_ENV}
    for arm, extra in (("none", ["--spec", "none"]),
                       ("dspark", ["--spec", "dspark", "--draft-model", str(drafter), "--k",
                                   str(cfg["arch"]["block_size"]), "--spec-json",
                                   json.dumps(t.get("spec", {"draft_sample_method": "probabilistic"}))])):
        p = spawn(run + extra + ["--out", str(Path(a.work) / f"tiny_{arm}.json")], logs / f"check_{arm}.log", env,
                  python=True)
        while p.poll() is None and not STOP.is_set():
            STOP.wait(10)
        log(f"check {arm} rc {p.poll()}")
    p = spawn(["python", "scripts/posttrain/infer/spec_decode_check.py", "compare", str(Path(a.work) / "tiny_none.json"),
               str(Path(a.work) / "tiny_dspark.json")], logs / "compare.log", python=True)
    p.wait()
    if t.get("refit", True) and not STOP.is_set():
        tiny_refit(a, cfg, drafter, logs)
    return 0


def tiny_refit(a, cfg: dict, drafter: Path, logs: Path) -> None:
    """Hot-swap check: server A starts with a perturbed drafter, server B with the trained one; push the trained
    drafter into A (oellm_disk, push_drafter.py); A's greedy outputs and spec counters must then equal B's."""
    t = cfg.get("tiny", {})
    pert = drafter.parent / "dspark_perturbed"
    k = str(cfg["arch"]["block_size"])
    tool = str(HERE / "push_drafter.py")
    p = spawn(["python", tool, "perturb", "--drafter", str(drafter), "--out", str(pert), "--scale", "0.5"],
              logs / "perturb.log", python=True)
    p.wait()
    env = {"RL_VLLM_DP": "1", "RL_VLLM_PREFIX_CACHING": "0", "RL_VLLM_MAX_MODEL_LEN": "2048", "RL_VLLM_GPU_MEM": "0.3",
           "RL_VLLM_MAX_NUM_SEQS": "16", "RL_VLLM_TRANSFER": "oellm_disk"}
    urls = {}
    for name, gpu, port, d in (("A", "0", 8311, pert), ("B", "1", 8312, drafter)):
        srv = server(a.model, port, {**env, "CUDA_VISIBLE_DEVICES": gpu}, spec_args(str(d), int(k), {}),
                     logs / f"refit_server_{name}.log")
        urls[name] = (f"http://127.0.0.1:{port}", srv)
    for name, (url, srv) in urls.items():
        if not wait_server(url, srv, 1800):
            log(f"refit check: server {name} not up")
            return
    meas = ["python", tool, "measure", "--prompts", t["prompts"], "--num-prompts", "16", "--max-tokens", "64",
            "--serial"]

    def measure(name: str, tag: str) -> None:
        q = spawn(meas + ["--url", urls[name][0], "--tag", tag], logs / f"refit_measure_{tag}.log", python=True)
        q.wait()

    measure("A", "A_perturbed")
    q = spawn(["python", tool, "push", "--url", urls["A"][0], "--drafter", str(drafter), "--sync-dir",
               str(drafter.parent / "refit_sync")], logs / "refit_push.log", python=True)
    q.wait()
    measure("A", "A_pushed")
    measure("B", "B_fresh")
    stop_procs()


STAGES = {"gen": stage_gen, "train": stage_train, "eval": stage_eval, "tiny": stage_tiny}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--config", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", required=True, help="the target HF export")
    ap.add_argument("--drafter", default="", help="eval: the drafter checkpoint dir (name contains 'dspark')")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], help="dspark_train.py --set overrides (train stage)")
    ap.add_argument("--segment-s", type=int, default=5 * 3600)
    ap.add_argument("--end-margin-s", type=int, default=900)
    ap.add_argument("--yield-priority", type=int, default=100)
    ap.add_argument("--yield-wait-s", type=float, default=120)
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--no-guard", action="store_true", help="skip placement guard + yield (never on the main host)")
    a = ap.parse_args(argv)
    t_start = time.time()
    os.chdir(ROOT)
    a.config = str(Path(a.config).resolve())
    cfg = load_cfg(a.config)
    nodes, rank = pt.pool_nodes()
    pool_dir = Path(os.environ.get("AUTOEXP_POOL_DIR", ""))
    host = os.environ.get("AUTOEXP_POOL_HOST", "")
    a.rid = os.environ.get("AUTOEXP_RUN_ID", "") or f"local{os.getpid()}"
    if not a.no_guard:
        if not (pool_dir.is_dir() and host and os.environ.get("AUTOEXP_RUN_ID")):
            log("not inside a pool run (AUTOEXP_POOL_DIR/HOST/RUN_ID unset): refusing")
            return 0
        bad = sg.placement_ok(nodes, sg.excluded_nodes(pool_dir, host))
        if bad:
            log(f"placed on nodes the main run may need: {bad}; exiting without starting")
            return 0
        why = sg.yield_reasons(pool_dir, host, a.rid, a.yield_priority, a.yield_wait_s)
        if why:
            log(f"not starting: {why}")
            return 0
        threading.Thread(target=sg.watcher, args=(pool_dir, host, a.rid, a), daemon=True).start()
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(s, lambda sig, _f: sg.stop(f"signal {sig}"))
    deadline = t_start + a.segment_s
    end = sg.allocation_end_ts()
    if end is not None and end - a.end_margin_s < deadline:
        deadline = end - a.end_margin_s
    log(f"stage {a.stage} rank {rank}/{len(nodes)} nodes {nodes} until {time.ctime(deadline)}; "
        f"stale {pt.kill_stale_workers()}")
    try:
        return STAGES[a.stage](a, cfg, nodes, rank, deadline)
    finally:
        stop_procs()
        log(f"rank {rank}: stop {sg.STOP_WHY}, shm cleaned {len(sg.clean_shm(t_start))} file(s)")


if __name__ == "__main__":
    sys.exit(main())
