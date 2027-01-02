#!/usr/bin/env python3
"""One-node DeepSeek-V4.1 teacher load/generation smoke on a JUPITER GH200 node.

Runs a vLLM server from the aarch64 vLLM 0.32 env (or any supplied python), waits for
/v1/models, sends a short chat request and reports load time, GPU memory, reply length
and basic tok/s.  It is a measurement helper for the JUPITER test phase; it does not
write training shards.

    python jupiter_teacher_smoke.py --python /path/to/venv/bin/python \
        --model /e/scratch/.../DeepSeek-V4.1-Flash-1214 --out /e/scratch/.../smoke
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ENV_DEFAULTS = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "VLLM_SAFETENSORS_PREFETCH_THREADS": "8",
    "VLLM_SAFETENSORS_PREFETCH_BLOCK_MB": "16",
    "VLLM_HANDSHAKE_TIMEOUT_MINS": "45",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "VLLM_LOGGING_LEVEL": "INFO",
}


def env_for(py: str, cache_root: str | Path | None = None) -> dict:
    """Environment for the server: offline defaults plus CUDA/NVRTC and ninja lookup paths.

    The vLLM 0.32 wheel keeps libnvrtc-builtins in nvidia/cu13/lib inside the env, but the
    Humming JIT loader looks for it through LD_LIBRARY_PATH. Without this path the first
    MXFP8 weight transform fails with ``failed to open libnvrtc-builtins.so.13.0``.
    """
    env = dict(os.environ)
    env.update(ENV_DEFAULTS)
    if cache_root is not None:
        root = Path(cache_root)
        env["HUMMING_CACHE_DIR"] = str(root / "humming_cache")
        env["HUMMING_TMP_DIR"] = str(root / "humming_tmp")
    env.setdefault("HUMMING_DISABLE_PARALLEL_BUILD", "1")
    env.setdefault("HUMMING_MAX_PARALLEL_BUILD_WORKERS", "1")
    # Do not resolve symlinks here: a venv's bin/python often links to the base interpreter,
    # and resolve() would discard the venv prefix that holds site-packages.
    prefix = Path(py).absolute().parent.parent
    libs: list[Path] = []
    for libdir in (prefix / "lib", prefix / "lib64"):
        libs += sorted(libdir.glob("python*/site-packages/nvidia/cu13/lib"))
    if libs:
        old = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(libs[0])] + ([old] if old else []))
    for candidate in (Path("/e/home/jusers/poeppel1/jupiter/work/venv/bin"),):
        if (candidate / "ninja").exists():
            path = env.get("PATH", "")
            if str(candidate) not in path.split(os.pathsep):
                env["PATH"] = str(candidate) + os.pathsep + path
    gcc_home = Path("/e/software/default/stages/2026/software/GCCcore/14.3.0")
    if (gcc_home / "bin" / "gcc").exists():
        path = env.get("PATH", "")
        if str(gcc_home / "bin") not in path.split(os.pathsep):
            env["PATH"] = str(gcc_home / "bin") + os.pathsep + path
    cuda_home = Path("/e/software/default/stages/2026/software/CUDA/13")
    if (cuda_home / "bin" / "nvcc").exists():
        env.setdefault("CUDA_HOME", str(cuda_home))
        env.setdefault("CUDA_PATH", str(cuda_home))
        path = env.get("PATH", "")
        if str(cuda_home / "bin") not in path.split(os.pathsep):
            env["PATH"] = str(cuda_home / "bin") + os.pathsep + path
        ld = env.get("LD_LIBRARY_PATH", "")
        cuda_lib = str(cuda_home / "targets" / "sbsa-linux" / "lib")
        if cuda_lib not in ld.split(os.pathsep):
            env["LD_LIBRARY_PATH"] = os.pathsep.join([ld, cuda_lib]) if ld else cuda_lib
    return env


def server_argv(py: str, model: str, port: int, max_len: int, gpu_mem: float,
                max_batch_tokens: int, layout: str) -> list[str]:
    argv = [py, "-m", "vllm.entrypoints.openai.api_server", "--model", model,
            "--served-model-name", "teacher", "--host", "127.0.0.1", "--port", str(port),
            "--trust-remote-code",
            "--tokenizer-mode", "deepseek_v41",
            "--reasoning-parser", "deepseek_v41",
            "--tool-call-parser", "deepseek_v41", "--enable-auto-tool-choice",
            "--language-model-only", "--kv-cache-dtype", "fp8",
            "--max-model-len", str(max_len),
            "--gpu-memory-utilization", str(gpu_mem),
            "--max-num-batched-tokens", str(max_batch_tokens),
            "--engram-config", '{"cpu_offload":true,"dp_shared_memory":false}',
            "--model-loader-extra-config",
            '{"enable_multithread_load": true, "num_threads": 16}',
            "--cpu-distributed-timeout-seconds", "5400",
            "--distributed-timeout-seconds", "3600"]
    if layout == "dp4":
        argv += ["--data-parallel-size", "4", "--enable-expert-parallel"]
    elif layout == "tp4":
        argv += ["--tensor-parallel-size", "4", "--enable-expert-parallel"]
    else:
        raise ValueError(f"unknown layout {layout!r}")
    return argv


def wait_models(port: int, timeout_s: int, proc: subprocess.Popen | None = None) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"server exited with code {proc.returncode} before answering")
        time.sleep(5)
    raise SystemExit(f"server did not answer within {timeout_s}s")


def post(port: int, body: dict, timeout: float = 3600.0) -> tuple[dict, float]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t


def nvidia() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception as exc:
        return repr(exc)


def run(py: str, model: str, port: int, out: Path, max_len: int, gpu_mem: float,
        max_batch_tokens: int, layout: str, wait_s: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    log = out / "server.log"
    env = env_for(py, out)
    argv = server_argv(py, model, port, max_len, gpu_mem, max_batch_tokens, layout)
    print("[smoke] LD_LIBRARY_PATH=" + env.get("LD_LIBRARY_PATH", ""), flush=True)
    print("[smoke] argv:", " ".join(argv), flush=True)
    with log.open("w") as lf:
        proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            took = wait_models(port, wait_s, proc)
            print(f"[smoke] server up after {took:.0f} s", flush=True)
            print("[smoke] gpu after load:", nvidia().replace("\n", " | "), flush=True)
            body = {"model": "teacher", "messages": [{"role": "user", "content": "What is 17 * 23?"}],
                    "max_tokens": 64, "temperature": 0.0}
            reply, dt = post(port, body)
            c = (reply.get("choices") or [{}])[0]
            u = reply.get("usage") or {}
            print(f"[smoke] chat dt={dt:.2f}s usage={u.get('prompt_tokens')}+{u.get('completion_tokens')} "
                  f"finish={c.get('finish_reason')} content={json.dumps((c.get('message') or {}).get('content'))[:300]}",
                  flush=True)
            # Decode throughput with a fixed number of tokens, 8 concurrent requests (ignore EOS).
            long_body = {"model": "teacher", "messages": [{"role": "user", "content": "Write a long story."}],
                         "max_tokens": 128, "temperature": 0.7, "ignore_eos": True}
            t0 = time.time()
            with cf.ThreadPoolExecutor(8) as ex:
                outs = list(ex.map(lambda _: post(port, long_body)[0], range(8)))
            elapsed = time.time() - t0
            toks = sum((o.get("usage") or {}).get("completion_tokens", 0) for o in outs)
            print(f"[smoke] decode x8 {toks} tok in {elapsed:.1f}s = {toks / elapsed:.1f} tok/s aggregate", flush=True)
            summary = {"load_s": took, "gpu": nvidia(), "chat": {"dt": dt, "usage": u,
                       "finish": c.get("finish_reason")}, "decode_x8_tok_s": toks / elapsed if elapsed else None}
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"[smoke] wrote {out / 'summary.json'}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            print(f"[smoke] server log tail:\n{log.read_text(errors='replace')[-2500:]}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-batch-tokens", type=int, default=4096)
    ap.add_argument("--layout", choices=("dp4", "tp4"), default="dp4")
    ap.add_argument("--wait-s", type=int, default=5400)
    a = ap.parse_args()
    return run(a.python, a.model, a.port, Path(a.out), a.max_len, a.gpu_mem, a.max_batch_tokens,
               a.layout, a.wait_s)


if __name__ == "__main__":
    raise SystemExit(main())
