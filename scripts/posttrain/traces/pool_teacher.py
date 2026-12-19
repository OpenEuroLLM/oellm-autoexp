#!/usr/bin/env python3
"""Serve a teacher of ``teachers.yaml`` inside a pool run, then benchmark it or generate synthetic data.

    # inside a pool step (rank 0 serves, rank > 0 runs the headless engines)
    python scripts/posttrain/traces/pool_teacher.py bench    --teacher ds41flash --tag bench_ds41flash
    python scripts/posttrain/traces/pool_teacher.py generate --teacher ds41flash --work .../gen_v0
    python scripts/posttrain/traces/pool_teacher.py serve    --teacher minimax_m31flash   # just serve, print URL

Everything the shell version had to quote — the ``--engram-config`` JSON, the DSpark
``--speculative-config`` JSON, the engine flags of the teacher's ``serve.args`` — is one argv element here, so
there is no second round of quoting to get wrong.

Serve profiles (``--profile NAME`` / ``$SERVE_PROFILE``): a named variant in the teacher's ``serve.profiles`` --
``args`` (engine flags that replace the same flags of the teacher / defaults), ``env`` (server environment) and
``client_env`` (environment of the generation clients, e.g. ``OELLM_DP_AFFINITY_RANKS``). No profile = the serve
block as before. Bench with ``--replay TRACE --arms ...`` replays recorded generation sessions
(scripts/posttrain/infer/replay_bench.py) instead of the synthetic 512-token levels.

Layout and engine come from the teacher's ``serve:`` block:
  * ``layout.data_parallel_size > 1`` -> DP x EP (one API server on rank 0, headless DP ranks elsewhere);
  * otherwise tensor x pipeline with ``--nnodes/--node-rank/--master-addr``.
  * ``--engine fork`` (our vLLM 0.32, ``setup_vllm_uv.sh``) or ``teacher`` (upstream 0.35,
    ``setup_vllm_teacher.sh``; adds ``--no-numa-bind`` because 0.35's NUMA assert fails inside the uv venv).

The container is entered once per node; bash only sources the setup script and execs the argv we hand it
(``bash -c 'source ... && exec "$@"'``), so no model path, JSON or flag is ever interpolated into a shell string.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import shlex
import socket
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

# REPO lets a staged copy (outside the checkout) still resolve config/ and scripts/ from a snapshot
ROOT = Path(os.environ.get("REPO") or Path(__file__).resolve().parents[3])

HYBRID_ENV = Path("/gpfs/projects/ehpc533/users/korbip/hybrid_v019")
MODELS = Path(os.environ.get("MODELS", "/gpfs/projects/ehpc533/users/korbip/models"))
SIF = Path(os.environ.get(
    "SIF", str(HYBRID_ENV / "container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif")))
TEACHERS_YAML = ROOT / "config/posttrain/traces/teachers.yaml"
SYNTH_YAML = ROOT / "config/posttrain/traces/synth_v0.yaml"
IFDEPS = Path(os.environ.get("IFDEPS", str(HYBRID_ENV / "posttrain_ifdeps")))
PY = Path(os.environ.get("PY", str(HYBRID_ENV / "autoexp_env/bin/python")))

# The pool step's PATH has no singularity module loaded; the login shell does. Prefer an absolute path.
SINGULARITY_CANDIDATES = ("/apps/GPP/SINGULARITY/4.1.5/bin/singularity", "/usr/bin/singularity")


def pick_singularity(exists=None) -> str:
    """The singularity binary to use, or "" when none is on disk (the caller then loads the module)."""
    exists = exists or (lambda p: Path(p).exists())
    for c in (shutil.which("singularity"), *SINGULARITY_CANDIDATES):
        if c and exists(c):
            return c
    return ""


SETUP = {
    "fork": "scripts/korbi/vllm/setup_vllm_uv.sh",
    "teacher": "scripts/korbi/vllm/setup_vllm_teacher.sh",
    "mistral": "scripts/korbi/vllm/setup_vllm_mistral.sh",   # Mistral's vLLM fork (Mistral 5 Flash)
}
# the setup script exports these; the inner bash expands them, so they must NOT travel as argv
PY_VAR = {"fork": "INFER_PY", "teacher": "TEACHER_PY", "mistral": "MISTRAL_PY"}

DSPARK = {
    "method": "dspark",
    "num_speculative_tokens": 5,
    "draft_sample_method": "probabilistic",
    "rejection_sample_method": "block",
    "enable_adaptive_verification": True,
}

# Mistral 5 Flash: the checkpoint's own multi-token-prediction head, 3 draft tokens (the card's serve command)
MTP3 = {"method": "mtp", "num_speculative_tokens": 3}

# The Engram tables are 192 GB of pinned host memory. The 0.35 layout shards them only over the node-local DP
# group and replicates across nodes (~189 GB on EVERY node), which exceeds the node's commit headroom. Our fork
# can shard them over TP x all DP ranks instead.
ENGRAM_ACROSS_DP = {"cpu_offload": True, "dp_shared_memory": False, "embedding_across_dp": True}

GENERATORS = (  # generator, item file (None = no items), default n
    ("nothink", "nothink.jsonl", 64),
    ("bridge", "bridge.jsonl", 32),
    ("mtif", "mtif.jsonl", 16),
    ("safety", "safety.jsonl", 32),
    ("identity", "identity.jsonl", 16),
    ("levels", "levels.jsonl", 8),
    ("chat", None, 16),
)


# ------------------------------------------------------------------------------------------------ serve block

def teacher_serve(name: str, cfg_path: Path = TEACHERS_YAML) -> dict:
    """The teacher's ``serve:`` block, flattened: weights, tp/pp/dp/ep, engine argv tail, env."""
    import yaml

    cfg = yaml.safe_load(Path(cfg_path).read_text())
    t = next((x for x in cfg["teachers"] if x["name"] == name), None)
    if t is None:
        raise SystemExit(f"teacher {name} not in {cfg_path}")
    s = t["serve"]
    lay = s.get("layout") or {}
    return {
        "weights": s["weights"],
        "tp": int(lay.get("tensor_parallel_size", 1)),
        "pp": int(lay.get("pipeline_parallel_size", 1)),
        "dp": int(lay.get("data_parallel_size", 1)),
        "ep": bool(lay.get("enable_expert_parallel")),
        "args": shlex.split(s.get("args") or ""),
        "env": {str(k): str(v) for k, v in (s.get("env") or {}).items()},
        "profiles": dict(s.get("profiles") or {}),
    }


def serve_profile(serve: dict, name: str) -> dict:
    """The named profile of a serve block: {"args": [...], "env": {...}, "client_env": {...}} (all empty for "")."""
    if not name:
        return {"args": [], "env": {}, "client_env": {}}
    prof = (serve.get("profiles") or {}).get(name)
    if prof is None:
        raise SystemExit(f"serve profile {name!r} not defined (profiles: {sorted(serve.get('profiles') or {})})")
    return {"args": shlex.split(prof.get("args") or ""),
            "env": {str(k): str(v) for k, v in (prof.get("env") or {}).items()},
            "client_env": {str(k): str(v) for k, v in (prof.get("client_env") or {}).items()}}


def profile_flags(defaults: Sequence[str], profile: Sequence[str], explicit: Sequence[str] = ()) -> list[str]:
    """Engine flags in precedence order: the defaults (e.g. the DSpark memory budget), replaced by the profile's,
    replaced by explicit ones (a sweep arm). Each later layer replaces a flag of the same name."""
    return _merge_flags(_merge_flags(list(defaults), list(profile)), list(explicit))


def pool_nodes() -> tuple[list[str], int]:
    """(nodes of this step, my rank). Pool steps export AUTOEXP_STEP_NODELIST; srun sets SLURM_NODEID."""
    nodelist = os.environ.get("AUTOEXP_STEP_NODELIST") or os.environ.get("SLURM_NODELIST") or ""
    nodes: list[str] = []
    if nodelist:
        out = subprocess.run(["scontrol", "show", "hostnames", nodelist], capture_output=True, text=True)
        nodes = [n for n in out.stdout.split() if n]
    if not nodes:
        nodes = [os.environ.get("HOSTNAME", "localhost").split(".")[0]]
    rank = int(os.environ.get("SLURM_NODEID", "0") or 0)
    return nodes, rank


def apply_layout(serve: dict, layout: str, nnodes: int = 1) -> dict:
    """Override the teacher's layout.

    "dp": data parallel x expert parallel, one DP rank per GPU (4 per node). More nodes mean more DP ranks, which
    is also how the 192 GB of Engram tables get split: 2 nodes put ~189 GB of pinned host memory on each node,
    which does not fit the node's commit limit (255 GiB, 72 GiB already committed), while 3 nodes need ~126 GB.
    "tppp": TP4 x PP2 (arm (a) of deepinfer_hopper.md §5.2), no cross-node DP store, but DSpark is refused.
    "tpep": TP x EP over all GPUs of all nodes (tp = 4 * nnodes, pp = 1, dp = 1): no DP store, no pipeline
    parallelism, so DSpark stays available and the Engram tables shard over the TP ranks.
    """
    if layout in ("", "auto"):
        return serve
    out = dict(serve)
    if layout == "dp":
        out.update(tp=1, pp=1, dp=4 * max(1, nnodes), ep=True)
    elif layout in ("tpep", "tp"):
        # tensor parallel across all GPUs of all nodes with expert parallel, no data parallel: there is no DP
        # rendezvous store, and the Engram tables shard over the TP ranks (8 ranks on 2 nodes -> ~101 GB/node).
        out.update(tp=4 * max(1, nnodes), pp=1, dp=1, ep=True)
    elif layout == "tppp":
        out.update(tp=4, pp=2, dp=1, ep=False)
    else:
        raise SystemExit(f"unknown layout {layout!r} (auto|dp|tppp)")
    return out


def _local_ipv4() -> list[str]:
    """The IPv4 addresses this node owns, in interface order (``hostname -I``); empty when unavailable."""
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    seen, out_list = set(), []
    for ip in out.split():
        if ip.count(".") == 3 and ip not in seen:
            seen.add(ip)
            out_list.append(ip)
    return out_list


def _can_bind(ip: str) -> bool:
    """Whether this node can bind ``ip`` (it owns that address)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((ip, 0))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def head_address(host: str, resolve=None, local=None, can_bind=None, is_head: bool = True) -> str:
    """The head node's routable address for the DP rendezvous.

    The pool renders MASTER_ADDR through `nslookup ... | grep Address` for the same reason: a bare hostname can
    resolve to an address the other node cannot reach, and the DP store then dies with DistNetworkError.

    Two failure modes are handled:
      - the resolved address is not owned by this node -> `OSError: [Errno 99] Cannot assign requested address`
        (measured 2026-12-15 on as07r5b20);
      - picking an arbitrary local address can be unreachable from the peer: 4 of 8 DP ranks timed out joining
        `/tcp://10.2.107.14:.../` (measured 2026-12-15), so the DNS-resolved address stays the first choice and
        is only replaced when this node cannot bind it.

    The bind test and the local fallback apply on the HEAD only (``is_head``). A peer (rank > 0) can never bind the
    head's address, so with the test it fell back to its OWN address and its headless engines waited for a
    front-end on their own node: every 2-node DP serve from a357cb45 (12-15 08:16) on failed with "Did not receive
    response from front-end process" (peer) / "4/8 clients joined" (head). A peer always uses the resolved address.
    """
    resolve = resolve or socket.gethostbyname
    can_bind = can_bind or _can_bind
    try:
        ip = resolve(host)
    except OSError:
        ip = ""
    usable = ip if ip and ip.count(".") == 3 else ""
    if not is_head:
        return usable or host
    if usable and can_bind(usable):
        return usable
    local = _local_ipv4() if local is None else list(local)
    for cand in local:
        if can_bind(cand):
            return cand
    return usable or host


def parallel_argv(serve: dict, nodes: list[str], rank: int) -> list[str]:
    """The parallel-layout flags for this rank (DP x EP, else tensor x pipeline)."""
    head = nodes[0]
    if serve["dp"] > 1:
        argv = ["--data-parallel-size", str(serve["dp"]),
                "--data-parallel-size-local", "4",
                "--data-parallel-address", head_address(head, is_head=rank == 0),
                "--data-parallel-rpc-port", "13345"]
        if serve["ep"]:
            argv.append("--enable-expert-parallel")
        if rank > 0:
            argv += ["--data-parallel-start-rank", str(rank * 4), "--headless"]
        return argv
    argv = ["--tensor-parallel-size", str(serve["tp"]),
            "--pipeline-parallel-size", str(serve["pp"])]
    if serve.get("ep"):
        # TP x EP without DP: experts sharded over the TP ranks (no DP store involved)
        argv.append("--enable-expert-parallel")
    if len(nodes) > 1:
        argv += ["--nnodes", str(len(nodes)), "--node-rank", str(rank), "--master-addr",
                 head_address(head, is_head=rank == 0)]
    if rank > 0:
        argv.append("--headless")
    return argv


def _merge_flags(base: Sequence[str], extra: Sequence[str]) -> list[str]:
    """base flags with the ones in ``extra`` removed, then extra appended.

    vLLM warns on duplicate keys and its choice of value is not guaranteed ("Found duplicate keys
    --gpu-memory-utilization, --engram-config"), so an override must replace the flag, not shadow it.
    """
    drop = {a for a in extra if a.startswith("--")}
    out: list[str] = []
    i = 0
    while i < len(base):
        a = base[i]
        if a in drop:
            i += 1
            if i < len(base) and not base[i].startswith("--"):
                i += 1
            continue
        out.append(a)
        i += 1
    return out + list(extra)


def engine_argv(serve: dict, nodes: list[str], rank: int, engine: str, port: int,
                spec: str = "", extra: Sequence[str] = ()) -> list[str]:
    """The ``vllm serve`` argv (no container, no shell). JSON arguments stay single elements."""
    base = ["-m", "vllm.entrypoints.cli.main", "serve", str(MODELS / serve["weights"]),
            "--served-model-name", "teacher", "--host", "0.0.0.0", "--port", str(port),
            "--gpu-memory-utilization", "0.90"]
    argv = base + parallel_argv(serve, nodes, rank)
    if spec == "dspark5":
        argv += ["--speculative-config", json.dumps(DSPARK, separators=(",", ":"))]
    elif spec == "mtp3":
        argv += ["--speculative-config", json.dumps(MTP3, separators=(",", ":"))]
    elif spec:
        raise SystemExit(f"unknown spec {spec!r}")
    # a teacher flag (or a sweep override) replaces the base default of the same name, so vLLM never sees a
    # duplicate ("Found duplicate keys --gpu-memory-utilization")
    argv = _merge_flags(argv, _merge_flags(serve["args"], extra))
    if engine in ("teacher", "mistral"):
        argv.append("--no-numa-bind")
    return argv


WARM_SNIPPET = (
    'if [ -n "$OELLM_WARM_CACHE" ]; then '
    'find "{weights}" -maxdepth 1 -name "*.safetensors" -print0 2>/dev/null | '
    'xargs -0 -P "${{OELLM_WARM_WORKERS:-64}}" -n 1 dd of=/dev/null bs=64M status=none >/dev/null 2>&1; fi; '
)


def container_argv(engine: str, serve_argv: Sequence[str], weights: str | None = None) -> list[str]:
    """singularity exec ... bash -c 'source <setup> && exec "$@"' bash <serve_argv...>.

    bash only sources the setup script (it exports $INFER_PY / $TEACHER_PY and the vLLM paths); the command
    itself arrives as positional parameters, so nothing is re-parsed by a shell.
    """
    # the interpreter is named here, not passed in: a positional parameter is not expanded again, so
    # "$TEACHER_PY" as an argv element would exec a file literally called $TEACHER_PY (exit 127)
    warm = WARM_SNIPPET.format(weights=weights) if weights else ""
    inner = f'{warm}source {SETUP[engine]} && exec "${{{PY_VAR[engine]}}}" "$@"'
    sing = pick_singularity()
    if sing:
        return [sing, "exec", "--nv", "-B", "/gpfs", str(SIF), "bash", "-c", inner, "bash", *serve_argv]
    # no binary on disk: let the module system provide it, then exec the argv unchanged
    return ["bash", "-c", 'module load singularity/4.1.5 >/dev/null 2>&1; exec "$@"', "bash",
            "singularity", "exec", "--nv", "-B", "/gpfs", str(SIF), "bash", "-c", inner, "bash", *serve_argv]


# ------------------------------------------------------------------------------------------------ helpers

WARM_CACHE = bool(os.environ.get("WARM_CACHE"))


def _env(serve: dict) -> dict:
    env = dict(os.environ)
    env.update(serve["env"])
    env.update(serve.get("profile_env") or {})
    if WARM_CACHE:
        env["OELLM_WARM_CACHE"] = "1"
    return env


STALE_PATTERNS = ("VLLM::Worker", "vllm.entrypoints.cli.main serve")


def kill_stale_workers(dry_run: bool = False, run=None) -> list[str]:
    """Kill vLLM workers left behind on THIS node by an earlier, killed teacher run.

    Measured 2026-12-14: a killed DeepSeek run left four `VLLM::Worker_TP` processes of 159 GB RSS each on
    as07r5b03/as07r5b09. Their pinned Engram pages pushed Committed_AS (284 GB) past CommitLimit (268 GB), so
    every later teacher run on those nodes was OOM-killed within seconds of starting to load. The pool allocates a
    node to one run at a time, and the training run never runs vLLM workers, so killing them here is safe.
    """
    run = run or subprocess.run
    killed: list[str] = []
    for pattern in STALE_PATTERNS:
        argv = ["pkill", "-9", "-f", pattern]
        if dry_run:
            killed.append(" ".join(argv))
            continue
        run(argv, capture_output=True)
        killed.append(" ".join(argv))
    return killed


def wait_models(url: str, timeout_s: int, proc: subprocess.Popen | None = None) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"server exited with {proc.returncode} before answering on {url}")
        time.sleep(10)
    raise SystemExit(f"server did not answer on {url} within {timeout_s}s")


def _serve_headless(serve: dict, nodes: list[str], rank: int, engine: str, port: int, spec: str,
                    extra: Sequence[str] = ()) -> int:
    """Rank > 0: run the headless engines in the foreground."""
    argv = container_argv(engine, engine_argv(serve, nodes, rank, engine, port, spec, extra),
                          weights=str(MODELS / serve["weights"]))
    print(f"[pool_teacher] rank {rank}: headless", flush=True)
    return subprocess.call(argv, env=_env(serve))


def _serve_with(callback, serve: dict, nodes, rank, engine, port, spec, wait_s,
                extra: Sequence[str] = ()) -> int:
    """Rank 0: serve in the background, run callback(url), then stop the server."""
    if rank > 0:
        return _serve_headless(serve, nodes, rank, engine, port, spec, extra)
    url = f"http://{nodes[0]}:{port}"
    argv = container_argv(engine, engine_argv(serve, nodes, rank, engine, port, spec, extra),
                          weights=str(MODELS / serve["weights"]))
    print(f"[pool_teacher] rank 0: serving {serve['weights']} on {url}", flush=True)
    proc = subprocess.Popen(argv, env=_env(serve))
    try:
        took = wait_models(url, wait_s, proc)
        print(f"[pool_teacher] server up after {took:.0f} s", flush=True)
        return callback(url)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def _bench(url: str, args) -> int:
    """bench_client needs transformers for the teacher's tokenizer; the autoexp env has none, the container does."""
    out = Path(args.work) / f"{args.tag}.bench.json"
    client = str(ROOT / "scripts/posttrain/infer/bench_client.py")
    tail = ["--url", url, "--tokenizer", str(MODELS / args.serve["weights"]), "--levels", args.levels,
            "--max-tokens", str(args.tokens), "--out", str(out)]
    if getattr(args, "replay", ""):
        # workload replay: the recorded sessions of the fleet; aff arms pin X-data-parallel-rank over the DP size
        tail += ["--replay", args.replay, "--arms", args.arms, "--format", args.replay_format,
                 "--concurrency", str(args.replay_conc), "--dp-ranks", str(max(1, args.serve.get("dp", 1))),
                 "--warmup-s", str(args.warmup_s), "--duration-s", str(args.duration_s)]
    sing = pick_singularity()
    env = dict(os.environ)
    env.setdefault("HF_HOME", str(Path(args.work) / "hf_home"))
    env.setdefault("HF_HUB_OFFLINE", "1")
    if sing:
        argv = [sing, "exec", "--nv", "-B", "/gpfs", str(SIF), "python3", client, *tail]
    else:
        argv = [str(PY), client, *tail]
    print(f"[pool_teacher] bench -> {out}", flush=True)
    return subprocess.call(argv, env=env)


def _generate(url: str, args) -> int:
    items_dir = Path(args.items) if args.items else Path(args.work).parent / "items_v0"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(IFDEPS / "pylibs")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.setdefault("OELLM_LID_MODEL", str(IFDEPS / "lid.176.ftz"))
    env.setdefault("NLTK_DATA", str(IFDEPS / "nltk_data"))
    env.setdefault("OELLM_NLTK_DATA", str(IFDEPS / "nltk_data"))
    synth = str(ROOT / "scripts/posttrain/traces/synth_data.py")
    out_dir = Path(args.work)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = {g: getattr(args, f"n_{g}") for g, _, _ in GENERATORS}
    rc = 0
    for gen, item_file, _ in GENERATORS:
        argv = [str(PY), synth, "run", "--config", args.config, "--teacher", args.teacher,
                "--aux-teacher", f"{args.teacher}_nothink", "--url", url, "--gen", gen,
                "--n", str(sizes[gen]), "--concurrency", str(args.concurrency), "--shuffle",
                "--out", str(out_dir / f"{gen}.jsonl")]
        if item_file:
            argv += ["--items", str(items_dir / item_file)]
        print(f"[pool_teacher] generate {gen} n={sizes[gen]}", flush=True)
        rc = subprocess.call(argv, env=env) or rc
    recs = sorted(str(p) for p in out_dir.glob("*.jsonl"))
    if recs:
        print("[pool_teacher] stats", flush=True)
        subprocess.call([str(PY), synth, "stats", "--records", *recs, "--out", str(out_dir / "stats.json")],
                        env=env)
        subprocess.call([str(PY), synth, "export", "--records", *recs, "--out", str(out_dir / "synth_sft.jsonl")],
                        env=env)
    return rc


# ------------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("serve", "bench", "generate"))
    ap.add_argument("--teacher", default=os.environ.get("TEACHER", "ds41flash"))
    ap.add_argument("--engine", default=os.environ.get("ENGINE", "fork"), choices=sorted(SETUP))
    ap.add_argument("--work", default=os.environ.get("WORK", ""), help="output dir (bench json / generator records)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8200")))
    ap.add_argument("--spec", default=os.environ.get("SPEC", ""), help='"" or dspark5')
    ap.add_argument("--layout", default=os.environ.get("LAYOUT", "auto"), choices=("auto", "dp", "tpep", "tp", "tppp"),
                    help="override the teachers.yaml layout: dp (DP x EP) or tppp (TP4 x PP2)")
    ap.add_argument("--extra-args", default=os.environ.get("EXTRA_ARGS", ""),
                    help="extra vLLM flags, appended after the teacher's own (a sweep can override them)")
    ap.add_argument("--engram-across-dp", action="store_true", default=bool(os.environ.get("ENGRAM_ACROSS_DP")),
                    help="override --engram-config to shard the tables over TP x all DP ranks (fork only)")
    ap.add_argument("--stagger-s", type=int, default=int(os.environ.get("STAGGER_S", "0")),
                    help="seconds to wait before launching rank>0 (rendezvous ordering)")
    ap.add_argument("--warm-cache", action="store_true", default=bool(os.environ.get("WARM_CACHE")),
                    help="read every safetensors shard with 16 parallel streams before starting the engine")
    ap.add_argument("--no-cleanup", action="store_true", default=bool(os.environ.get("NO_CLEANUP")),
                    help="do not kill stale vLLM workers of earlier killed runs on this node")
    ap.add_argument("--wait-s", type=int, default=int(os.environ.get("WAIT_S", "5400")))
    ap.add_argument("--teachers-yaml", default=str(TEACHERS_YAML))
    ap.add_argument("--profile", default=os.environ.get("SERVE_PROFILE", ""),
                    help="named serve profile of the teacher (serve.profiles in teachers.yaml); '' = none")
    # bench: workload replay (scripts/posttrain/infer/replay_bench.py)
    ap.add_argument("--replay", default=os.environ.get("REPLAY", ""), help="replay trace (workload_trace.py export)")
    ap.add_argument("--arms", default=os.environ.get("ARMS", "g2:lb,g2:aff,g2:off,g1:lb,g1:aff"))
    ap.add_argument("--replay-format", default=os.environ.get("REPLAY_FORMAT", "ds"), choices=("ds", "inkling"))
    ap.add_argument("--replay-conc", type=int, default=int(os.environ.get("REPLAY_CONC", "384")))
    ap.add_argument("--warmup-s", type=float, default=float(os.environ.get("WARMUP_S", "90")))
    ap.add_argument("--duration-s", type=float, default=float(os.environ.get("DURATION_S", "330")))
    # bench
    ap.add_argument("--levels", default=os.environ.get("LEVELS", "8,32,64"))
    ap.add_argument("--tokens", type=int, default=int(os.environ.get("TOKENS", "512")))
    ap.add_argument("--tag", default=os.environ.get("TAG", ""))
    # generate
    ap.add_argument("--items", default=os.environ.get("ITEMS", ""))
    ap.add_argument("--config", default=os.environ.get("CFG", str(SYNTH_YAML)))
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("CONC", "64")))
    for gen, _, default_n in GENERATORS:
        ap.add_argument(f"--n-{gen}", dest=f"n_{gen}", type=int,
                        default=int(os.environ.get(f"N_{gen.upper()}", str(default_n))))
    a = ap.parse_args(argv)
    global WARM_CACHE
    WARM_CACHE = bool(a.warm_cache)
    if not a.work:
        raise SystemExit("--work (or WORK) is required for bench/generate")
    if not a.tag:
        a.tag = f"{a.mode}_{a.teacher}"
    _nodes, _rank = pool_nodes()
    a.serve = apply_layout(teacher_serve(a.teacher, Path(a.teachers_yaml)), a.layout, len(_nodes))
    if a.layout == "tppp" and a.spec:
        print("[pool_teacher] TP x PP refuses speculative decoding; ignoring --spec", flush=True)
        a.spec = ""
    if not a.no_cleanup:
        print(f"[pool_teacher] cleanup: {kill_stale_workers()}", flush=True)
    nodes, rank = _nodes, _rank
    if a.stagger_s and rank > 0:
        # The head's DP store must exist before the headless ranks handshake; starting both at once races
        # (measured 2026-12-15: the peer waited 45 min for a front-end that was waiting for it).
        print(f"[pool_teacher] rank {rank}: staggering {a.stagger_s * rank}s", flush=True)
        time.sleep(a.stagger_s * rank)
    print(f"[pool_teacher] {a.teacher} engine {a.engine} rank {rank}/{len(nodes)} nodes {nodes}", flush=True)
    prof = serve_profile(a.serve, a.profile)
    a.serve["profile_env"] = prof["env"]
    extra = shlex.split(a.extra_args or "")
    if a.engram_across_dp:
        extra += ["--engram-config", json.dumps(ENGRAM_ACROSS_DP, separators=(",", ":"))]
    # the profile replaces the teacher's flags; explicit --extra-args (a sweep arm) replace the profile's
    extra = profile_flags([], prof["args"], extra)
    if a.profile:
        print(f"[pool_teacher] serve profile {a.profile}: {prof}", flush=True)
    if a.mode == "serve":
        if rank > 0:
            return _serve_headless(a.serve, nodes, rank, a.engine, a.port, a.spec, extra)
        url = f"http://{nodes[0]}:{a.port}"
        argv = container_argv(a.engine, engine_argv(a.serve, nodes, rank, a.engine, a.port, a.spec, extra),
                              weights=str(MODELS / a.serve["weights"]))
        proc = subprocess.Popen(argv, env=_env(a.serve))
        try:
            print(f"[pool_teacher] up after {wait_models(url, a.wait_s, proc):.0f} s at {url}", flush=True)
            return 0
        finally:
            proc.send_signal(signal.SIGTERM)
    if a.mode == "bench":
        return _serve_with(lambda url: _bench(url, a), a.serve, nodes, rank, a.engine, a.port, a.spec,
                           a.wait_s, extra)
    return _serve_with(lambda url: _generate(url, a), a.serve, nodes, rank, a.engine, a.port, a.spec,
                       a.wait_s, extra)


if __name__ == "__main__":
    sys.exit(main())
