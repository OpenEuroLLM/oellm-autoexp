#!/usr/bin/env python3
"""FP4 expert serving + QAT measurements as a low-priority MN5 pool run (docs/nucleus_hybrid_posttraining/fp4_serving.md).

Runs inside a pool step (config/experiments/korbi/posttrain/fp4_serving_mn5.yaml) under the placement guard and
yield of synthgen_run.py (``--wrap``): every node must be an excluded one, and the run stops when a main run waits.
Each phase runs the vLLM runtime of the snapshot in the training image (pool_teacher.container_argv) and writes
into ``--work/<phase>``; a failing phase is logged and the next one runs.

Phases (``--phases``, comma list, in this order):
  tests    GPU unit tests (tests/unit/quant/test_fp4_quant.py: Megatron fake quant == vLLM quantizer, the FP4
           MoE kernel) on GPU 0
  kernel   fp4_moe_bench.py at the 84B shapes (E=90: DP4 x EP4, E=360: one GPU), bf16 / fp8 w8a16 / FP4
  q4eval   q4_eval_84b.py with the FP4 variants (full-depth, layer-streamed, one GPU; ``--reuse-prep`` copies
           the tokens + compact Engram tables of an earlier run)
  refit    run_gpu_tests.sh refit on tiny exports with OELLM_MOE_FP4 (in-place refit == fresh server, CUDA graphs)
  rl       run_gpu_tests.sh rl (nccl) three times: bf16 server + trainer / FP4 server + bf16 trainer / FP4 server +
           QAT trainer (--qat-format <fmt>): |logp_trainer - logp_rollout| per collection
  serve    the 84B served by vllm_server.sh per arm (``--arms``: fp8 | <fp4 format> | single_<fp4 format>):
           memory (load / KV / max concurrency at 16k), decode tok/s at ``--levels``, prompt logprobs of the
           q4eval tokens (NLL, |dlogp|, top-1 vs the fp8 arm)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
import pool_teacher as pt  # noqa: E402

EXPORT = "/gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_105000"
HYB = "/gpfs/projects/ehpc533/users/korbip/hybrid_v019"
ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TRITON_CACHE_DIR": f"{HYB}/cache/triton",
       "TRITON_LIBCUDA_PATH": "/.singularity.d/libs", "CC": "gcc-13", "CXX": "g++-13", "OMP_NUM_THREADS": "8"}


def log(msg: str) -> None:
    print(f"[fp4_pool {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sing(argv: list[str]) -> list[str]:
    """``argv`` in the training image without the vLLM setup (scripts that source it themselves)."""
    s = pt.pick_singularity() or "singularity"
    return [s, "exec", "--nv", "-B", "/gpfs", str(pt.SIF), "bash", "-c", 'exec "$@"', "bash", *argv]


def run(argv: list[str], out: Path, env: dict | None = None, timeout: float | None = None) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    e = {**os.environ, **ENV, **(env or {})}
    e.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)  # the pool step sets 1; Megatron-FSDP refuses it (rl phase)
    log(f"run > {out}: {' '.join(argv[-12:])[:300]}")
    with open(out, "a") as f:
        try:
            return subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=ROOT, timeout=timeout,
                                  start_new_session=True).returncode
        except subprocess.TimeoutExpired:
            return 124


def py(args: list[str]) -> list[str]:
    """$INFER_PY <args> in the image (the snapshot's vLLM runtime)."""
    return pt.container_argv("fork", args)


# ------------------------------------------------------------------------------------------------ phases

def phase_tests(a, work: Path) -> dict:
    rc = run(py(["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "tests/unit/quant/test_fp4_quant.py"]),
             work / "pytest.log", {"CUDA_VISIBLE_DEVICES": "0"}, timeout=1800)
    tail = (work / "pytest.log").read_text().strip().splitlines()[-1:]
    return {"rc": rc, "summary": tail}


def phase_kernel(a, work: Path) -> dict:
    res = {}
    for e in a.kernel_experts.split(","):
        out = work / f"bench_E{e}.json"
        rc = run(py(["scripts/posttrain/quant/fp4_moe_bench.py", "--experts", e, "--ms", a.kernel_ms,
                     "--formats", a.formats, "--qat-cost"] + (["--tune"] if a.tune else []) + ["--out", str(out)]),
                 work / f"bench_E{e}.log", {"CUDA_VISIBLE_DEVICES": "0"}, timeout=3600)
        res[e] = rc
    return res


def phase_q4eval(a, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    if a.reuse_prep:
        for f in Path(a.reuse_prep).iterdir():
            if f.name == "tokens.pt" or re.fullmatch(r"engram\d+_(rows|unique)\.npy", f.name):
                if not (work / f.name).exists():
                    shutil.copy2(f, work / f.name)
    env = {"CUDA_VISIBLE_DEVICES": str(a.q4_gpu), "Q4_CPU_BUDGET": "1e9", "OELLM_MHC_IMPL": "triton",
           "OELLM_FUSION_IMPL": "triton", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if a.variants:
        env["Q4_VARIANTS"] = a.variants
    rcs = {}
    for cmd in ("prep", "run", "report"):
        for _ in range(50):  # exit 75 = resume (CPU budget); unlimited here, but keep the loop
            rc = run(py(["scripts/posttrain/quant/q4_eval_84b.py", cmd, "--model", a.model, "--work", str(work)]),
                     work / "q4_eval.log", env, timeout=4 * 3600)
            if rc != 75:
                break
        rcs[cmd] = rc
        if rc:
            break
    rep = work / "report.json"
    if rep.exists():
        rows = json.loads(rep.read_text())["variants"]
        rcs["variants"] = rows if isinstance(rows, list) else rows
    return rcs


def phase_refit(a, work: Path) -> dict:
    env = {"REFIT_VARIANTS": "vlayer_bf16 vlayer_fp8", "REFIT_SERVER_ENV": f"OELLM_MOE_FP4={a.fmt}"}
    rc = run(sing(["bash", "scripts/posttrain/gpu_tests/run_gpu_tests.sh", str(work), "refit"]), work / "run.log",
             env, timeout=3 * 3600)
    return {"rc": rc, "results": _results(work)}


def phase_rl(a, work: Path) -> dict:
    arms = {
        "bf16": {},
        "fp4_noqat": {"RL_SERVER_ENV": f"OELLM_MOE_FP4={a.fmt}"},
        # EP 1: the experts' FSDP buckets are sharded over the 2 trainer GPUs, so QAT fake-quantizes them in the
        # gathers and the pushed weights stay unquantized (an unsharded bucket is quantized in place)
        "fp4_qat": {"RL_SERVER_ENV": f"OELLM_MOE_FP4={a.fmt}",
                    "RL_TRAIN_ARGS": f"--qat-format {a.fmt} --qat-targets experts --expert-model-parallel-size 1"},
        "bf16_ep1": {"RL_TRAIN_ARGS": "--expert-model-parallel-size 1"},
        "fp4_noqat_ep1": {"RL_SERVER_ENV": f"OELLM_MOE_FP4={a.fmt}", "RL_TRAIN_ARGS": "--expert-model-parallel-size 1"},
    }
    res = {}
    for name in a.rl_arms.split(","):
        w = work / name
        rc = run(sing(["bash", "scripts/posttrain/gpu_tests/run_gpu_tests.sh", str(w), "rl"]), w / "run.log",
                 {"RL_MODES": "nccl", **arms[name]}, timeout=3 * 3600)
        diffs = []
        for lf in sorted(w.glob("rl/train_rl_nccl.log")) + sorted(w.glob("*/train_rl_nccl.log")):
            diffs += [float(x) for x in re.findall(r" mean_abs_logprob_diff=([0-9.e+-]+)", lf.read_text())]
        res[name] = {"rc": rc, "mean_abs_logprob_diff": diffs, "results": _results(w)}
        log(f"rl {name}: {res[name]}")
    return res


def _results(w: Path) -> list[str]:
    f = w / "results.txt"
    return f.read_text().strip().splitlines()[-12:] if f.exists() else []


def _health(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def _server_memory(logf: Path) -> dict:
    text = logf.read_text(errors="replace") if logf.exists() else ""
    pats = {"model_load_gib": r"Model loading took ([0-9.]+) ?GiB",
            "kv_cache_gib": r"Available KV cache memory: ([0-9.]+) ?GiB",
            "kv_tokens": r"GPU KV cache size: ([0-9,]+) tokens",
            "max_concurrency": r"Maximum concurrency for [0-9,]+ tokens per request: ([0-9.]+)x"}
    return {k: re.findall(p, text) for k, p in pats.items()}


def _serving_memory(url: str) -> dict:
    """KV-cache size from /metrics (vllm:cache_config_info) and the GPUs' used memory (nvidia-smi)."""
    out: dict = {}
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=30) as r:
            text = r.read().decode()
        info = re.search(r"vllm:cache_config_info\{([^}]*)\}", text)
        if info:
            kv = dict(re.findall(r'(\w+)="([^"]*)"', info.group(1)))
            out["cache_config"] = {k: kv.get(k) for k in ("num_gpu_blocks", "block_size", "cache_dtype",
                                                         "gpu_memory_utilization")}
    except OSError as exc:
        out["metrics_error"] = repr(exc)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    out["nvidia_smi_mib"] = smi.stdout.strip().splitlines()
    return out


def phase_serve(a, work: Path) -> dict:
    res = {}
    port = a.port
    tokens = Path(a.tokens) if a.tokens else None
    for arm in a.arms.split(","):
        w = work / arm
        w.mkdir(parents=True, exist_ok=True)
        single = arm.startswith("single_")
        fmt = arm.removeprefix("single_")
        env = {"RL_VLLM_PREFIX_CACHING": "0", "RL_VLLM_TRANSFER": "oellm_disk", "VLLM_CONFIGURE_LOGGING": "1",
               "VLLM_LOGGING_LEVEL": "INFO",
               "RL_VLLM_MAX_MODEL_LEN": str(a.max_model_len), "RL_VLLM_GPU_MEM": str(a.gpu_mem),
               "CUDA_VISIBLE_DEVICES": "0" if single else "0,1,2,3", "RL_VLLM_DP": "1" if single else "4"}
        if fmt == "bf16":
            env["OELLM_MOE_FP8"] = ""
        elif fmt != "fp8":
            env["OELLM_MOE_FP4"] = fmt
        if single:  # the whole model on one GPU: ~10 GiB left for KV / CKDA state (one Mamba block per sequence)
            env.update(RL_VLLM_GPU_MEM=str(a.single_gpu_mem), RL_VLLM_MAX_NUM_SEQS="256")
            env["RL_VLLM_COMPILATION"] = json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                                     "max_cudagraph_capture_size": 256})
        logf = w / "server.log"
        e = {**os.environ, **ENV, **env}
        log(f"serve {arm}: starting ({env})")
        t0 = time.time()
        with open(logf, "w") as f:
            srv = subprocess.Popen(sing(["bash", "scripts/posttrain/rl/vllm_server.sh", a.model, str(port)]),
                                   stdout=f, stderr=subprocess.STDOUT, env=e, cwd=ROOT, start_new_session=True)
        url = f"http://127.0.0.1:{port}"
        up = False
        while srv.poll() is None and time.time() - t0 < a.start_timeout:
            if _health(url):
                up = True
                break
            time.sleep(10)
        r = {"up": up, "start_s": round(time.time() - t0), "memory": _server_memory(logf)}
        if up:
            # the base export has no chat template (chat requests answer 400): plain completions
            client = ["scripts/posttrain/infer/bench_client.py", "--unseeded", "--url", url, "--tokenizer", a.model,
                      "--api", "completions"]
            r["serving_memory"] = _serving_memory(url)
            run(py(client + ["--levels", "4", "--max-tokens", "16"]), w / "warmup.txt", timeout=1800)
            levels = a.levels_single if single else a.levels
            for c in levels.split(","):
                run(py(client + ["--levels", c, "--max-tokens", str(a.max_tokens), "--temperature", "1.0",
                                 "--out", str(w / f"bench_c{c}.json")]), w / "bench.txt", timeout=3600)
            if tokens is not None and tokens.exists():
                run(py(["scripts/posttrain/quant/fp4_logprob_eval.py", "score", "--url", url, "--tokens", str(tokens),
                        "--out", str(w / "prompt_logprobs.pt")]), w / "score.log", timeout=3600)
        else:
            log(f"serve {arm}: not up after {r['start_s']} s (rc {srv.poll()})")
        _terminate(srv)
        for p in Path("/dev/shm").glob("oellm_engram_*"):
            try:
                p.unlink()
            except OSError:
                pass
        r["memory"] = _server_memory(logf)
        res[arm] = r
        log(f"serve {arm}: {json.dumps(r)}")
    if tokens is not None:
        run(py(["scripts/posttrain/quant/fp4_logprob_eval.py", "compare", "--dir", str(work), "--ref", "fp8"]),
            work / "compare.log", timeout=600)
    return res


def _terminate(proc: subprocess.Popen, grace: float = 60) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        return
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


PHASES = {"tests": phase_tests, "kernel": phase_kernel, "q4eval": phase_q4eval, "refit": phase_refit,
          "rl": phase_rl, "serve": phase_serve}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--phases", default="tests,kernel,q4eval")
    ap.add_argument("--model", default=EXPORT)
    ap.add_argument("--fmt", default="nvfp4m", help="the FP4 format of refit / rl")
    ap.add_argument("--formats", default="nvfp4,nvfp4m,mxfp4", help="kernel bench formats")
    ap.add_argument("--kernel-experts", default="90,360")
    ap.add_argument("--kernel-ms", default="1,4,16,64,128,256,512,1024,2048")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--variants", default="exp_q4_k_m,exp_q8_0,exp_nvfp4,exp_nvfp4m,exp_mxfp4,exp_mxfp4u,exp_mxfp4m,"
                                          "exp_shared_nvfp4m,dense_nvfp4m")
    ap.add_argument("--reuse-prep", default="/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/int4qat/q4eval2")
    ap.add_argument("--q4-gpu", type=int, default=1)
    ap.add_argument("--rl-arms", default="bf16_ep1,fp4_noqat_ep1,fp4_qat")
    ap.add_argument("--arms", default="fp8,nvfp4m,single_nvfp4m")
    ap.add_argument("--levels", default="1,64,256,1024")
    ap.add_argument("--levels-single", default="1,16,64")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--single-gpu-mem", type=float, default=0.93)
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--start-timeout", type=float, default=3600)
    ap.add_argument("--tokens", default="", help="token rows (q4eval tokens.pt) for the prompt-logprob comparison")
    ap.add_argument("--serial", dest="parallel_q4eval", action="store_false",
                    help="do not run q4eval in a child process next to the other phases")
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    stamp = (ROOT / "SYNC_STAMP").read_text().splitlines()[:1] if (ROOT / "SYNC_STAMP").exists() else []
    summary = {"args": vars(a), "snapshot": str(ROOT), "sync_stamp": stamp, "node": os.uname().nodename,
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "rid": os.environ.get("AUTOEXP_RUN_ID"), "phases": {}}
    phases = [p for p in a.phases.split(",") if p]
    bg = None
    if a.parallel_q4eval and "q4eval" in phases and len(phases) > 1:
        # q4eval holds one GPU (--q4-gpu) for ~30-60 min: a child process runs it next to the GPU-0 phases
        phases.remove("q4eval")
        sub = list(argv if argv is not None else sys.argv[1:])
        sub[sub.index("--phases") + 1] = "q4eval"
        bg = subprocess.Popen([sys.executable, __file__, *sub], env={**os.environ, "FP4_POOL_CHILD": "1"},
                              start_new_session=True)
    for p in phases:
        t0 = time.time()
        try:
            r = PHASES[p](a, work / p)
        except Exception as exc:  # a failing phase does not stop the others
            r = {"error": repr(exc)}
        r["seconds"] = round(time.time() - t0)
        summary["phases"][p] = r
        (work / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        log(f"phase {p}: {json.dumps(r, default=str)[:2000]}")
    if bg is not None:
        bg.wait()
        sub_sum = work / "summary_q4eval.json"
        if sub_sum.exists():
            summary["phases"]["q4eval"] = json.loads(sub_sum.read_text())["phases"].get("q4eval")
    out = work / ("summary_q4eval.json" if os.environ.get("FP4_POOL_CHILD") else "summary.json")
    out.write_text(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
