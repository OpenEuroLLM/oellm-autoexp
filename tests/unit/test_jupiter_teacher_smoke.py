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


def test_env_for_adds_nvidia_nvrtc_library_path(tmp_path):
    mod = _load()
    py = tmp_path / "env" / "bin" / "python"
    lib = tmp_path / "env" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "lib"
    py.parent.mkdir(parents=True)
    py.write_text("")
    lib.mkdir(parents=True)
    env = mod.env_for(str(py))
    assert str(lib) in env["LD_LIBRARY_PATH"].split(":")
    assert env["HF_HUB_OFFLINE"] == "1"
    # A symlinked bin/python must still use the venv prefix, not the symlink target.
    link = tmp_path / "env" / "bin" / "python-link"
    link.symlink_to("/usr/bin/python3")
    env2 = mod.env_for(str(link))
    assert str(lib) in env2["LD_LIBRARY_PATH"].split(":")


def test_env_for_cuda_home_is_optional():
    mod = _load()
    env = mod.env_for("/nonexistent/bin/python")
    assert isinstance(env, dict)
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1"


def test_env_for_includes_gcc_when_present():
    mod = _load()
    env = mod.env_for("/nonexistent/bin/python")
    assert isinstance(env, dict)
    assert "PATH" in env


def test_env_for_isolates_humming_cache(tmp_path):
    mod = _load()
    env = mod.env_for("/nonexistent/bin/python", tmp_path)
    assert env["HUMMING_CACHE_DIR"] == str(tmp_path / "humming_cache")
    assert env["HUMMING_TMP_DIR"] == str(tmp_path / "humming_tmp")
    assert env["HUMMING_DISABLE_PARALLEL_BUILD"] == "1"
