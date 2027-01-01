import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts/posttrain/traces/jupiter_teacher_smoke.py"


def _load():
    spec = importlib.util.spec_from_file_location("jsmoke", SMOKE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_server_argv_dp4_and_tp4():
    mod = _load()
    dp = mod.server_argv("python", "/model", 18300, 32768, 0.9, 4096, "dp4")
    assert "--data-parallel-size" in dp and dp[dp.index("--data-parallel-size") + 1] == "4"
    assert "--enable-expert-parallel" in dp and "--trust-remote-code" in dp
    assert "--tokenizer-mode" in dp and "deepseek_v41" in dp
    tp = mod.server_argv("python", "/model", 18300, 65536, 0.95, 1024, "tp4")
    assert tp[tp.index("--tensor-parallel-size") + 1] == "4"
    assert tp[tp.index("--max-model-len") + 1] == "65536"


def test_env_defaults_are_offline_and_prefetch_tuned():
    mod = _load()
    assert mod.ENV_DEFAULTS["HF_HUB_OFFLINE"] == "1"
    assert mod.ENV_DEFAULTS["VLLM_SAFETENSORS_PREFETCH_THREADS"] == "8"
    assert mod.ENV_DEFAULTS["VLLM_HANDSHAKE_TIMEOUT_MINS"] == "45"
