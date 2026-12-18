"""pool_teacher.py: argv construction for the teacher server (no GPU, no container).

The point of these tests is the quoting: the engine flags, the Engram JSON and the DSpark JSON must each arrive as
ONE argv element, because the shell never re-parses them.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("pool_teacher", ROOT / "scripts/posttrain/traces/pool_teacher.py")
PT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PT)

DP_SERVE = {
    "weights": "DeepSeek-V4.1-Flash-1017", "tp": 1, "pp": 1, "dp": 8, "ep": True,
    "args": ["--tokenizer-mode", "deepseek_v41",
             "--engram-config", '{"cpu_offload":true,"dp_shared_memory":false}',
             "--language-model-only", "--kv-cache-dtype", "fp8", "--max-model-len", "65536"],
    "env": {"VLLM_USE_V2_MODEL_RUNNER": "1"},
}
TPPP_SERVE = {"weights": "GLM-5.3", "tp": 4, "pp": 4, "dp": 1, "ep": False,
              "args": ["--kv-cache-dtype", "fp8"], "env": {}}


import pytest


@pytest.fixture(autouse=True)
def _no_local_interfaces(monkeypatch):
    """Tests pin the resolved address; the machine's real interfaces must not leak into them."""
    monkeypatch.setattr(PT, "_local_ipv4", lambda: [])
    monkeypatch.setattr(PT, "_can_bind", lambda ip: True)


def test_dp_rank0_flags():
    got = PT.parallel_argv(DP_SERVE, ["n1", "n2"], 0)
    assert got[:6] == ["--data-parallel-size", "8", "--data-parallel-size-local", "4",
                       "--data-parallel-address", "n1"]
    assert "--enable-expert-parallel" in got
    assert "--headless" not in got and "--data-parallel-start-rank" not in got


def test_dp_rank1_is_headless_with_start_rank():
    got = PT.parallel_argv(DP_SERVE, ["n1", "n2"], 1)
    i = got.index("--data-parallel-start-rank")
    assert got[i + 1] == "4"
    assert "--headless" in got


def test_tensor_pipeline_flags():
    got = PT.parallel_argv(TPPP_SERVE, ["a", "b", "c", "d"], 2)
    assert got[:4] == ["--tensor-parallel-size", "4", "--pipeline-parallel-size", "4"]
    assert got[got.index("--nnodes") + 1] == "4"
    assert got[got.index("--node-rank") + 1] == "2"
    assert got[got.index("--master-addr") + 1] == "a"
    assert "--headless" in got
    assert not any(a.startswith("--data-parallel") for a in got)


def test_single_node_tensor_pipeline_has_no_rendezvous():
    got = PT.parallel_argv(TPPP_SERVE, ["a"], 0)
    assert "--nnodes" not in got and "--headless" not in got


def test_engram_and_spec_json_are_single_argv_elements():
    argv = PT.engine_argv(DP_SERVE, ["n1", "n2"], 0, "fork", 8200, spec="dspark5")
    i = argv.index("--engram-config")
    assert json.loads(argv[i + 1]) == {"cpu_offload": True, "dp_shared_memory": False}
    j = argv.index("--speculative-config")
    spec = json.loads(argv[j + 1])
    assert spec["method"] == "dspark" and spec["num_speculative_tokens"] == 5
    assert spec["enable_adaptive_verification"] is True
    assert not any("'" in a for a in argv), "no shell quotes may survive in argv"


def test_engine_chooses_python_variable_and_numa_flag():
    fork = PT.engine_argv(DP_SERVE, ["n1", "n2"], 0, "fork", 8200)
    teacher = PT.engine_argv(DP_SERVE, ["n1", "n2"], 0, "teacher", 8200)
    assert fork[:3] == ["-m", "vllm.entrypoints.cli.main", "serve"]
    assert not any("$" in a for a in fork), "no shell variable may travel as argv"
    assert "--no-numa-bind" not in fork
    assert teacher[-1] == "--no-numa-bind"


def test_unknown_spec_is_rejected():
    with pytest.raises(SystemExit):
        PT.engine_argv(DP_SERVE, ["n1"], 0, "fork", 8200, spec="eagle")


def test_container_argv_hands_the_command_over_as_positional_parameters(monkeypatch):
    monkeypatch.setattr(PT, "pick_singularity", lambda exists=None: "/usr/bin/singularity")
    serve = PT.engine_argv(TPPP_SERVE, ["a", "b", "c", "d"], 1, "teacher", 8300)
    argv = PT.container_argv("teacher", serve)
    assert argv[:6] == ["/usr/bin/singularity", "exec", "--nv", "-B", "/gpfs", str(PT.SIF)]
    assert argv[6] == "bash" and argv[7] == "-c"
    assert argv[8] == 'source scripts/korbi/vllm/setup_vllm_teacher.sh && exec "${TEACHER_PY}" "$@"'
    assert argv[9] == "bash"
    assert argv[10:] == serve  # verbatim, no re-quoting


def test_container_argv_loads_the_module_when_no_binary_is_on_disk(monkeypatch):
    monkeypatch.setattr(PT, "pick_singularity", lambda exists=None: "")
    serve = PT.engine_argv(TPPP_SERVE, ["a"], 0, "fork", 8300)
    argv = PT.container_argv("fork", serve)
    assert argv[:2] == ["bash", "-c"] and "module load singularity" in argv[2]
    assert argv[3] == "bash" and argv[4] == "singularity"
    assert argv[-len(serve):] == serve


def test_pick_singularity_prefers_an_existing_path():
    assert PT.pick_singularity(lambda p: p == PT.SINGULARITY_CANDIDATES[0]) == PT.SINGULARITY_CANDIDATES[0]
    assert PT.pick_singularity(lambda p: False) in ("", None) or PT.pick_singularity(lambda p: False) == ""


def test_teacher_serve_reads_the_serve_block(tmp_path):
    cfg = tmp_path / "teachers.yaml"
    cfg.write_text("""
teachers:
  - name: t1
    serve:
      weights: W
      layout: {tensor_parallel_size: 4, pipeline_parallel_size: 2}
      args: >-
        --tokenizer-mode deepseek_v41 --engram-config '{"cpu_offload":true}' --max-model-len 65536
      env: {VLLM_USE_V2_MODEL_RUNNER: "1"}
""")
    got = PT.teacher_serve("t1", cfg)
    assert got["weights"] == "W" and (got["tp"], got["pp"], got["dp"], got["ep"]) == (4, 2, 1, False)
    assert got["args"][got["args"].index("--engram-config") + 1] == '{"cpu_offload":true}'
    assert got["env"] == {"VLLM_USE_V2_MODEL_RUNNER": "1"}
    with pytest.raises(SystemExit):
        PT.teacher_serve("nope", cfg)


def test_pool_nodes_falls_back_to_the_hostname(monkeypatch):
    for k in ("AUTOEXP_STEP_NODELIST", "SLURM_NODELIST", "SLURM_NODEID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOSTNAME", "as07r5b11.local")
    nodes, rank = PT.pool_nodes()
    assert nodes == ["as07r5b11"] and rank == 0


def test_apply_layout_overrides():
    assert PT.apply_layout(DP_SERVE, "auto") is DP_SERVE
    tppp = PT.apply_layout(DP_SERVE, "tppp")
    assert (tppp["tp"], tppp["pp"], tppp["dp"], tppp["ep"]) == (4, 2, 1, False)
    dp2 = PT.apply_layout(TPPP_SERVE, "dp", 2)
    assert (dp2["tp"], dp2["pp"], dp2["dp"], dp2["ep"]) == (1, 1, 8, True)
    dp3 = PT.apply_layout(TPPP_SERVE, "dp", 3)
    assert dp3["dp"] == 12 and dp3["ep"] is True
    with pytest.raises(SystemExit):
        PT.apply_layout(DP_SERVE, "tp8")


def test_extra_args_replace_a_flag_instead_of_duplicating_it():
    argv = PT.engine_argv(DP_SERVE, ["n1"], 0, "teacher", 8200, extra=["--kv-cache-dtype", "bf16"])
    assert argv.count("--kv-cache-dtype") == 1, "a duplicate flag makes vLLM warn and pick unpredictably"
    assert argv[argv.index("--kv-cache-dtype") + 1] == "bf16"
    assert argv[-1] == "--no-numa-bind"


def test_engram_across_dp_is_a_python_dict_not_a_shell_string():
    extra = ["--engram-config", json.dumps(PT.ENGRAM_ACROSS_DP, separators=(",", ":"))]
    argv = PT.engine_argv(DP_SERVE, ["n1", "n2"], 0, "fork", 8200, extra=extra)
    i = len(argv) - 1 - argv[::-1].index("--engram-config")
    assert json.loads(argv[i + 1]) == {"cpu_offload": True, "dp_shared_memory": False, "embedding_across_dp": True}
    assert not any("'" in a for a in argv)


def test_bench_runs_in_the_container_where_transformers_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(PT, "pick_singularity", lambda exists=None: "/usr/bin/singularity")
    seen = {}

    def fake_call(argv, env=None):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr(PT.subprocess, "call", fake_call)
    a = type("A", (), {"work": str(tmp_path), "tag": "t", "levels": "8", "tokens": "16",
                       "serve": {"weights": "W"}})()
    assert PT._bench("http://h:8200", a) == 0
    argv = seen["argv"]
    assert argv[0] == "/usr/bin/singularity" and "python3" in argv
    assert argv[argv.index("--tokenizer") + 1] == str(PT.MODELS / "W")
    assert (tmp_path / "t.bench.json").as_posix().endswith("t.bench.json")


def test_engram_override_replaces_the_teacher_config():
    extra = ["--engram-config", json.dumps(PT.ENGRAM_ACROSS_DP, separators=(",", ":"))]
    argv = PT.engine_argv(DP_SERVE, ["n1", "n2"], 0, "fork", 8200, extra=extra)
    assert argv.count("--engram-config") == 1
    assert json.loads(argv[argv.index("--engram-config") + 1])["embedding_across_dp"] is True


def test_head_address_resolves_to_an_ip(monkeypatch):
    # local=set(): no interface information, so the resolved address is kept
    ok = lambda ip: True
    assert PT.head_address("as07r5b11", resolve=lambda h: "10.1.2.3", local=[], can_bind=ok) == "10.1.2.3"
    assert PT.head_address("as07r5b11", resolve=lambda h: "not-an-ip", local=[], can_bind=ok) == "as07r5b11"

    def boom(h):
        raise OSError("nope")

    assert PT.head_address("as07r5b11", resolve=boom, local=[], can_bind=lambda ip: False) == "as07r5b11"


def test_dp_address_is_the_resolved_ip(monkeypatch):
    monkeypatch.setattr(PT, "head_address", lambda h, resolve=None, local=None, can_bind=None, is_head=True:
                        "10.9.9.9")
    got = PT.parallel_argv(DP_SERVE, ["as07r5b11", "as07r5b20"], 1)
    assert got[got.index("--data-parallel-address") + 1] == "10.9.9.9"


def test_kill_stale_workers_targets_only_vllm_workers():
    calls = []

    class R:
        returncode = 0

    def fake_run(argv, capture_output=True):
        calls.append(argv)
        return R()

    got = PT.kill_stale_workers(run=fake_run)
    assert all(c[0] == "pkill" and c[1] == "-9" for c in calls)
    assert any("VLLM::Worker" in c[3] for c in calls)
    assert any("vllm.entrypoints.cli.main serve" in c[3] for c in calls)
    assert len(got) == len(calls) == 2
    assert all("pkill -9 -f" in g for g in PT.kill_stale_workers(dry_run=True))


def test_head_address_prefers_an_address_the_node_owns():
    """A resolved IP that is not local makes the DP store die with EADDRNOTAVAIL (measured 2026-12-15)."""
    from scripts.posttrain.traces.pool_teacher import head_address

    ok = lambda ip: True
    bad = lambda ip: False
    # a bindable resolved address wins: it is the one the peer reached in the working runs
    assert head_address("n1", resolve=lambda h: "10.2.107.14", local=["10.9.9.9"], can_bind=ok) == "10.2.107.14"
    # the resolved address is not owned by this node -> a local one
    owned = lambda ip: ip == "10.2.107.14"  # this node owns only the local address
    assert head_address("n1", resolve=lambda h: "10.2.107.99", local=["10.2.107.14"], can_bind=owned) == "10.2.107.14"
    # nothing local known: keep the resolved address
    assert head_address("n1", resolve=lambda h: "10.2.107.99", local=[], can_bind=bad) == "10.2.107.99"
    # resolution fails: the name, or a bindable local address
    assert head_address("n1", resolve=lambda h: (_ for _ in ()).throw(OSError("x")), local=[], can_bind=bad) == "n1"
    assert head_address("n1", resolve=lambda h: (_ for _ in ()).throw(OSError("x")), local=["10.0.0.5"], can_bind=ok) == "10.0.0.5"


def test_tpep_layout_is_tensor_and_expert_parallel_only():
    """TP x EP across nodes: no data parallel, hence no DP rendezvous store and DSpark stays available."""
    s = PT.apply_layout({"weights": "x"}, "tpep", 2)
    assert (s["tp"], s["pp"], s["dp"], s["ep"]) == (8, 1, 1, True)
    s1 = PT.apply_layout({"weights": "x"}, "tpep", 1)
    assert (s1["tp"], s1["pp"], s1["dp"], s1["ep"]) == (4, 1, 1, True)
    argv = PT.parallel_argv(dict(s), ["n1", "n2"], 1)
    assert "--enable-expert-parallel" in argv and "--headless" in argv
    assert argv[argv.index("--tensor-parallel-size") + 1] == "8"
    assert argv[argv.index("--pipeline-parallel-size") + 1] == "1"
    assert "--data-parallel-size" not in argv


def test_warm_snippet_uses_64_workers_by_default():
    PT.WARM_CACHE = True
    try:
        argv = PT.container_argv("fork", ["-m", "x"], weights="/w")
    finally:
        PT.WARM_CACHE = False
    inner = argv[argv.index("-c") + 1]
    assert "OELLM_WARM_WORKERS:-64" in inner and "dd of=/dev/null" in inner


def test_peer_uses_the_resolved_head_address_without_a_bind_test(monkeypatch):
    """12-15/16: on rank 1 the bind test of the HEAD's address always failed (a node cannot bind another node's IP),
    so the peer fell back to its own address and every 2-node DP serve timed out in the handshake."""
    bad = lambda ip: False
    assert PT.head_address("n1", resolve=lambda h: "10.2.107.14", local=["10.2.107.131"], can_bind=bad,
                           is_head=False) == "10.2.107.14"
    assert PT.head_address("n1", resolve=lambda h: (_ for _ in ()).throw(OSError("x")), local=["10.2.107.131"],
                           can_bind=bad, is_head=False) == "n1"
    # the head keeps its fallback for an address it does not own
    assert PT.head_address("n1", resolve=lambda h: "10.2.107.99", local=["10.2.107.14"],
                           can_bind=lambda ip: ip == "10.2.107.14") == "10.2.107.14"


def test_both_ranks_pass_the_same_dp_address(monkeypatch):
    """Head and peer must name the same rendezvous address; the peer's own interfaces are never used."""
    monkeypatch.setattr(PT.socket, "gethostbyname", lambda h: {"as07r1b14": "10.2.107.14"}[h])
    monkeypatch.setattr(PT, "_local_ipv4", lambda: ["10.2.107.131"])           # the peer's own address
    monkeypatch.setattr(PT, "_can_bind", lambda ip: ip == "10.2.107.131")       # running on the peer
    nodes = ["as07r1b14", "as07r5b03"]
    a1 = PT.parallel_argv(DP_SERVE, nodes, 1)
    assert a1[a1.index("--data-parallel-address") + 1] == "10.2.107.14"
    monkeypatch.setattr(PT, "_can_bind", lambda ip: ip == "10.2.107.14")        # running on the head
    a0 = PT.parallel_argv(DP_SERVE, nodes, 0)
    assert a0[a0.index("--data-parallel-address") + 1] == "10.2.107.14"
