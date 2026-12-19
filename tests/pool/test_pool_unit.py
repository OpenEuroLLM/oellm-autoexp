"""Unit tests of the pool's monitor side (oellm_autoexp/monitor/pool.py).

No processes: the monitor loop runs against FakeSlurmClient, and the tests play
the supervisor by writing the files it would write (info.env, alive, state,
started, rc). The end-to-end behaviour against real batch shells is in
test_pool_e2e.py.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from oellm_autoexp.monitor.loop import JobFileStore, JobRecord, MonitorLoop
from oellm_autoexp.monitor.pool import (
    PoolHostConfig,
    PoolLayout,
    PoolManager,
    check_fits_host,
    create_or_update_pool,
    parse_slurm_time,
    pool_tag,
    read_run_state,
    render_step_script,
    submit_request,
    write_rc,
)
from oellm_autoexp.monitor.slurm_client import SlurmClient, SlurmClientConfig
from oellm_autoexp.monitor.submission import SlurmJobConfig
from oellm_autoexp.slurm_gen.client import FakeSlurmClientConfig
from oellm_autoexp.slurm_gen.schema import SbatchConfig, SlurmConfig

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- fixtures
def _slurm(
    tmp: Path, name: str, *, nodes: int = 2, template: str = "templates/base.sbatch", **sbatch
) -> SlurmConfig:
    sb = SbatchConfig(
        nodes=nodes, time=sbatch.pop("time", "01:00:00"), account=sbatch.pop("account", "acc")
    )
    for key, value in sbatch.items():
        setattr(sb, key, value)
    return SlurmConfig(
        template_path=str(REPO / template),
        script_dir=str(tmp / name),
        log_dir=str(tmp / name),
        name=name,
        command=["echo hello"],
        sbatch=sb,
    )


def _host_definition(tmp: Path, nodes: int = 2) -> SlurmJobConfig:
    slurm = _slurm(tmp, "hostjob", nodes=nodes, template="templates/pool_host.sbatch")
    slurm = replace(
        slurm, command=['bash scripts/pool/supervisor.sh "$AUTOEXP_POOL_DIR" "$AUTOEXP_POOL_HOST"']
    )
    return SlurmJobConfig(name="hostjob", log_path=str(tmp / "pool" / "slurm-%j.log"), slurm=slurm)


def _run_definition(
    tmp: Path, pool_dir: Path, name: str, *, nodes: int = 1, priority: int = 0, **sbatch
) -> SlurmJobConfig:
    return SlurmJobConfig(
        name=name,
        log_path=str(tmp / name / "slurm-%j.log"),
        slurm=_slurm(tmp, name, nodes=nodes, **sbatch),
        pool_dir=str(pool_dir),
        metadata={"pool_priority": priority, "pool_enqueued_ts": time.time()},
    )


class Env:
    def __init__(self, tmp: Path, **cfg) -> None:
        self.tmp = tmp
        self.session = tmp / "session"
        self.store = JobFileStore(self.session)
        self.layout = create_or_update_pool(
            tmp / "pool",
            host_definition=_host_definition(tmp),
            config=PoolHostConfig(name="unitpool", **{"min_remaining_s": 0, **cfg}),
            session_dir=self.session,
        )
        self.slurm = SlurmClient(SlurmClientConfig(base_client=FakeSlurmClientConfig()))
        self.loop = MonitorLoop(
            self.store, slurm_client=self.slurm, show_poll_state=False, no_error_catching=True
        )
        self.fake = self.slurm._client

    def add_run(self, name: str, **kw) -> str:
        record = JobRecord(
            job_id=name, definition=_run_definition(self.tmp, self.layout.root, name, **kw)
        )
        self.store.upsert(record)
        return name

    def poll(self, n: int = 1) -> None:
        for _ in range(n):
            self.loop.observe_once()

    def rec(self, job_id: str) -> JobRecord:
        return self.store.load(job_id, include_finished=True)

    def hosts(self) -> list[JobRecord]:
        hosts = [r for r in self.store.load_all(include_finished=True) if PoolManager.is_host(r)]
        return sorted(hosts, key=lambda r: r.job_id)

    def host_up(
        self, record: JobRecord, *, start_ts: float | None = None, idle_since: float | None = None
    ) -> str:
        """Play SLURM + supervisor: the host's job is RUNNING and its
        supervisor is up."""
        hid = record.definition.metadata["pool_host_id"]
        self.fake.set_state(record.runtime.runtime_job_id, "RUNNING")
        hdir = self.layout.host_dir(hid)
        (hdir / "assign").mkdir(parents=True, exist_ok=True)
        start = start_ts or time.time()
        (hdir / "info.env").write_text(
            f"SLURM_JOB_ID={record.runtime.runtime_job_id}\nNUM_NODES=2\nNODELIST=a,b\nSTART_TS={int(start)}\n"
        )
        (hdir / "alive").write_text("")
        (hdir / "state").write_text(f"idle {int(idle_since or start)} 2\n")
        return hid

    def start_run(self, rid: str, hid: str) -> None:
        (self.layout.run_dir(rid) / "started").write_text(
            f"host={hid}\njob=1\nstep_index=1\nnodes=a\nts={int(time.time())}\n"
        )

    def assigned(self, hid: str) -> list[str]:
        d = self.layout.host_dir(hid) / "assign"
        return sorted(p.name for p in d.iterdir()) if d.exists() else []


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    return Env(tmp_path)


# ---------------------------------------------------------------- helpers
def test_parse_slurm_time():
    assert parse_slurm_time("12:00:00") == 43200
    assert parse_slurm_time("1-02:00:00") == 93600
    assert parse_slurm_time("30") == 1800
    assert parse_slurm_time("05:30") == 330
    assert parse_slurm_time("2-0") == 172800
    assert parse_slurm_time(None) is None
    assert parse_slurm_time("UNLIMITED") is None


def test_pool_tag_has_no_underscore():
    # expand_log_path splits "A_B" into array id / index
    assert pool_tag("speed_ablation_n64") == "speed-ablation-n64"
    assert "_" not in pool_tag("a_b.c")


def test_run_state_mapping(tmp_path):
    layout = PoolLayout(tmp_path)
    for rid, (rc, status) in {
        "p.0001": ("0 completed", "COMPLETED"),
        "p.0002": ("3 failed", "FAILED"),
        "p.0003": ("0 cancelled", "CANCELLED"),
        "p.0004": ("0 preempted", "PREEMPTED"),
        "p.0005": ("-1 host_lost", "PREEMPTED"),
        "p.0006": ("-1 insufficient_nodes", "PREEMPTED"),
        "p.0007": ("143 timeout", "TIMEOUT"),
        "p.0008": ("1 completed", "FAILED"),
    }.items():
        layout.run_dir(rid).mkdir(parents=True)
        (layout.run_dir(rid) / "rc").write_text(rc)
        assert read_run_state(layout, rid).status == status, rid
    layout.run_dir("p.0009").mkdir()
    assert read_run_state(layout, "p.0009").status == "PENDING"
    (layout.run_dir("p.0009") / "started").write_text("host=host001\nts=1\n")
    state = read_run_state(layout, "p.0009")
    assert (state.status, state.host) == ("RUNNING", "host001")


def test_render_step_script_rewrites_allocation_wide_settings(tmp_path):
    slurm = _slurm(
        tmp_path, "train", nodes=2, template="templates/jupiter.sbatch", cpus_per_task=288
    )
    slurm = replace(
        slurm,
        env={
            "MASTER_ADDR": '$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)',
            "MASTER_PORT": "20074",
            "NUM_NODES": "$SLURM_JOB_NUM_NODES",
            "NUM_GPUS": "$((4*SLURM_NNODES))",
        },
        srun_opts="--kill-on-bad-exit=0",
        launcher_cmd="apptainer exec img",
    )
    text = render_step_script(slurm, "pool.0003", log_path=str(tmp_path / "x.log"))
    assert text.startswith("#!/bin/bash\n# [pool] step script of run pool.0003")
    # the job's own header documents what it asked for, but is not live
    assert "\n#SBATCH" not in text and "#   #SBATCH --nodes=2" in text
    assert "SLURM_JOB_NODELIST" not in text.split("echo")[0]
    assert '"$AUTOEXP_STEP_NODELIST"' in text and "export NUM_NODES=$AUTOEXP_STEP_NUM_NODES" in text
    assert "$((4*AUTOEXP_STEP_NUM_NODES))" in text
    assert "export MASTER_PORT=$(( MASTER_PORT + AUTOEXP_STEP_INDEX % 64 ))" in text
    srun = next(line for line in text.splitlines() if line.startswith("srun "))
    # the job's own options first, the pool's pinning last (srun: last one wins)
    assert srun.index("--kill-on-bad-exit=0") < srun.index("--nodes=$AUTOEXP_STEP_NUM_NODES")
    for flag in (
        '--nodelist="$AUTOEXP_STEP_NODELIST"',
        '--job-name="$AUTOEXP_RUN_ID"',
        "--cpus-per-task=288",
        "--ntasks=$AUTOEXP_STEP_NTASKS",
    ):
        assert flag in srun
    assert "bash -c 'apptainer exec img echo hello'" in srun


def test_check_fits_host(tmp_path):
    host = _host_definition(tmp_path, nodes=4)
    assert check_fits_host(_run_definition(tmp_path, tmp_path, "ok", nodes=4), host) == []
    big = check_fits_host(_run_definition(tmp_path, tmp_path, "big", nodes=8), host)
    assert big and "needs 8 nodes" in big[0]
    other = check_fits_host(_run_definition(tmp_path, tmp_path, "acc", account="other"), host)
    assert other and "account" in other[0]


# ---------------------------------------------------------------- submit / cancel
def test_submit_writes_a_self_contained_run(env):
    pm = PoolManager()
    rid = pm.submit(
        _run_definition(
            env.tmp, env.layout.root, "job_a", nodes=2, time="00:30:00", exclude="x1,x2"
        )
    )
    assert rid == "unitpool.0001"
    rd = env.layout.run_dir(rid)
    meta = (rd / "meta.env").read_text()
    assert "NODES=2" in meta and "MAX_RUNTIME_S=1800" in meta and "EXCLUDE=x1,x2" in meta
    assert f"LOG={env.tmp / 'job_a' / 'slurm-unitpool.0001.log'}" in meta
    assert (rd / "step.sh").read_text().startswith("#!/bin/bash")
    assert json.loads((rd / "run.json").read_text())["name"] == "job_a"
    assert pm.squeue() == {rid: "PENDING"}
    assert pm.submit(_run_definition(env.tmp, env.layout.root, "job_b")) == "unitpool.0002"


def test_cancel_semantics(env):
    pm = PoolManager()
    queued = pm.submit(_run_definition(env.tmp, env.layout.root, "q"))
    assigned = pm.submit(_run_definition(env.tmp, env.layout.root, "a"))
    running = pm.submit(_run_definition(env.tmp, env.layout.root, "r"))
    (env.layout.run_dir(assigned) / "assigned").write_text("host001\n")
    (env.layout.run_dir(running) / "started").write_text("host=host001\nts=1\n")
    for rid in (queued, assigned, running):
        pm.cancel(rid)
    # never handed to a supervisor: closed by the manager right away
    assert read_run_state(env.layout, queued).status == "CANCELLED"
    # a supervisor owns these: they only get the stop file, and the supervisor writes rc
    assert read_run_state(env.layout, assigned).status == "PENDING"
    assert read_run_state(env.layout, running).status == "RUNNING"
    assert (env.layout.run_dir(assigned) / "stop").exists() and (
        env.layout.run_dir(running) / "stop"
    ).exists()


# ---------------------------------------------------------------- scheduling
def test_work_creates_and_submits_a_host_then_assigns(env):
    env.add_run("job_a")
    env.poll()  # run queued, host record created
    assert len(env.hosts()) == 1
    rid = env.rec("job_a").runtime.runtime_job_id
    assert read_run_state(env.layout, rid).status == "PENDING"
    env.poll()  # host submitted
    host = env.hosts()[0]
    assert host.runtime.submitted and host.definition.slurm.env["AUTOEXP_POOL_HOST"] == "host001"
    assert (
        Path(host.definition.slurm.script_path).read_text().count("scripts/pool/supervisor.sh") == 1
    )
    env.poll()
    assert env.assigned("host001") == []  # PENDING host: nothing assigned yet
    hid = env.host_up(env.hosts()[0])
    env.poll()
    assert env.assigned(hid) == [rid]
    assert (env.layout.run_dir(rid) / "assigned").read_text().strip() == hid
    # the supervisor runs and finishes it
    env.start_run(rid, hid)
    env.poll()
    assert env.rec("job_a").runtime.last_status == "RUNNING"
    write_rc(env.layout, rid, 0, "completed")
    env.poll()
    assert env.rec("job_a").runtime.final_state == "finished"


def test_a_squeue_timeout_keeps_states_and_still_starts_the_run(env, monkeypatch):
    # JUPITER 2026-10-28: squeue took > 120 s for ~20 min. The poll aborted, the pool tick
    # stopped, and a host that started meanwhile got no run and released itself.
    import subprocess

    env.add_run("job_a")
    env.poll()
    env.poll()  # host submitted
    env.poll()  # host seen PENDING
    rid = env.rec("job_a").runtime.runtime_job_id
    host = env.hosts()[0]
    hid = env.host_up(host)  # the allocation starts and its supervisor comes up

    def slow():
        raise subprocess.TimeoutExpired("squeue", 120)

    monkeypatch.setattr(env.slurm, "squeue", slow)
    before = time.time()
    env.poll()  # must not raise
    assert env.rec(host.job_id).runtime.last_status == "PENDING"  # no invented transition
    assert env.rec("job_a").runtime.final_state is None
    assert env.assigned(hid) == [rid]  # started on the supervisor's own heartbeat
    assert env.layout.monitor_alive.stat().st_mtime >= before - 1  # the pool tick went on


def test_a_dying_host_does_not_cost_the_queued_successor(env):
    # JUPITER 2026-10-29 04:09: a node failure ended the running host (SLURM: COMPLETING, the
    # supervisor gone). successor_delay_s then wanted no successor, the dying host still counted,
    # and the monitor cancelled the queued successor -- 6 h of queue age lost.
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=1, successor_delay_s=600, host_stale_s=60)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(3)
    old = env.host_up(env.hosts()[0], start_ts=time.time() - 900)  # past successor_delay_s
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    env.start_run(rid, old)
    env.poll(3)
    hosts = env.hosts()
    assert len(hosts) == 2 and hosts[1].runtime.submitted  # the successor waits in the queue
    successor = hosts[1].job_id
    # the node fails: the allocation is going away, its supervisor is gone
    env.fake.set_state(hosts[0].runtime.runtime_job_id, "COMPLETING")
    (env.layout.host_dir(old) / "alive").unlink()
    env.poll(2)
    assert env.rec(successor).runtime.final_state is None, "the queued successor was cancelled"


def _throughput_line(tok):
    return (
        "[default3]: [2026-11-01 05:00:00.0] iteration   305000/  894000 | elapsed time per "
        f"iteration (ms): 8000.0 | Tokens per second per GPU (Tok/s/GPU): {tok} |\n"
    )


def _slow_guard(below=2000.0):
    from oellm_autoexp.monitor.actions import LogEventConfig, ReleaseHostActionConfig

    return LogEventConfig(
        name="slow_throughput_release",
        pattern=r"Tok/s/GPU\): ([0-9.]+)",
        pattern_type="threshold",
        threshold_below=below,
        threshold_consecutive=5,
        threshold_skip_first=2,
        action=ReleaseHostActionConfig(reason="throughput below the floor"),
    )


def _running_with_guard(env, below=2000.0):
    env.add_run("train")
    rec = env.rec("train")
    rec.definition.log_events = [_slow_guard(below)]
    env.store.upsert(rec)
    env.poll(3)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    env.start_run(rid, hid)
    env.poll()
    log = Path(env.rec("train").definition.log_path.replace("%j", rid))
    log.parent.mkdir(parents=True, exist_ok=True)
    return hid, rid, log


def test_slow_throughput_releases_the_host_after_n_in_a_row(env):
    # JUPITER 2026-11-01: the fabric was congested, runs trained at half speed on every host --
    # stop them (checkpoint) and give the allocation back instead of burning double GPU hours
    hid, rid, log = _running_with_guard(env)
    exit_file = env.layout.host_dir(hid) / "control" / "exit"
    log.write_text("".join(_throughput_line(v) for v in (300, 900)))  # warm-up: skipped
    env.poll()
    with log.open("a") as fh:
        fh.write("".join(_throughput_line(v) for v in (1000, 1100, 950, 1200)))
    env.poll()
    assert not exit_file.exists()  # 4 in a row: not yet
    with log.open("a") as fh:
        fh.write(_throughput_line(1050))
    env.poll()
    assert exit_file.exists() and "throughput below the floor" in exit_file.read_text()
    assert env.rec("train").runtime.final_state is None  # the job stays, only the host goes


def _running_with_node_check_guard(env, below=2000.0):
    hid, rid, log = _running_with_guard(env, below)
    rec = env.rec("train")
    rec.definition.log_events[0].action.node_check_first = True
    env.store.upsert(rec)
    return hid, rid, log


def test_slow_throughput_first_stops_the_run_for_a_node_check_then_releases(env):
    # JUPITER 2026-11-08: below 1500 tok/s/GPU, check the host's nodes first (exclude bad ones,
    # restart on the same allocation); release the host only if that did not heal it
    hid, rid, log = _running_with_node_check_guard(env)
    exit_file = env.layout.host_dir(hid) / "control" / "exit"
    preempt_file = env.layout.run_dir(rid) / "preempt"
    log.write_text("".join(_throughput_line(v) for v in (300, 900, 1000, 1000, 1000, 1000, 1000)))
    env.poll()
    assert preempt_file.exists() and "node check" in preempt_file.read_text()
    assert not exit_file.exists(), "the host must survive the first time: node check first"
    with log.open("a") as fh:  # still slow after the check
        fh.write("".join(_throughput_line(1000) for _ in range(5)))
    env.poll()
    assert exit_file.exists() and "still after a node check" in exit_file.read_text()


def test_a_node_check_long_ago_does_not_release_the_host(env):
    hid, rid, log = _running_with_node_check_guard(env)
    marker = env.layout.host_dir(hid) / "node_check_requested"
    marker.write_text(f"{time.time() - 3 * 3600} old-run slow\n")  # outside the 2 h window
    log.write_text("".join(_throughput_line(v) for v in (300, 900, 1000, 1000, 1000, 1000, 1000)))
    env.poll()
    assert (env.layout.run_dir(rid) / "preempt").exists()
    assert not (env.layout.host_dir(hid) / "control" / "exit").exists()


def test_a_fast_value_resets_the_count(env):
    hid, rid, log = _running_with_guard(env)
    log.write_text(
        "".join(_throughput_line(v) for v in (300, 900, 1000, 1000, 1000, 1999, 2100))
        + "".join(_throughput_line(v) for v in (1000, 1000, 1000, 1000))
    )
    env.poll()
    assert not (env.layout.host_dir(hid) / "control" / "exit").exists()


def test_a_slow_phase_that_ended_in_a_backlog_does_not_release(env):
    # JUPITER 2026-11-02: the login nodes went down for 2 h; the restarted monitor read the whole
    # backlog at once, found a slow stretch from mid-maintenance and released a host that was
    # back at full speed. Only a streak still running at the newest value counts.
    hid, rid, log = _running_with_guard(env)
    exit_file = env.layout.host_dir(hid) / "control" / "exit"
    log.write_text(
        "".join(_throughput_line(v) for v in (300, 900))
        + "".join(_throughput_line(1000) for _ in range(8))  # long slow phase ...
        + "".join(_throughput_line(2500) for _ in range(3))  # ... over by now
    )
    env.poll()
    assert not exit_file.exists()
    with log.open("a") as fh:  # a slow phase that is still going does fire
        fh.write("".join(_throughput_line(1000) for _ in range(5)))
    env.poll()
    assert exit_file.exists()


def test_the_guard_is_off_at_zero(env):
    hid, rid, log = _running_with_guard(env, below=0.0)
    log.write_text("".join(_throughput_line(10) for _ in range(20)))
    env.poll()
    assert not (env.layout.host_dir(hid) / "control" / "exit").exists()


def test_no_work_no_host_and_min_hosts(env, tmp_path):
    env.poll(3)
    assert env.hosts() == []
    meta = env.layout.load_meta()
    meta["config"]["min_hosts"] = 1
    env.layout.write_meta(meta)
    env.poll()
    assert len(env.hosts()) == 1


def test_priority_and_fifo_order(env):
    for name, prio in (("first", 0), ("second", 0), ("urgent", 5)):
        env.add_run(name, priority=prio)
        time.sleep(0.01)
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    assert env.assigned(hid) == [env.rec("urgent").runtime.runtime_job_id]


def test_run_too_big_for_degraded_host_is_not_assigned(env):
    env.add_run("needs2", nodes=2)
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    (env.layout.host_dir(hid) / "state").write_text(
        f"idle {int(time.time())} 1\n"
    )  # one node excluded
    env.poll()
    assert env.assigned(hid) == []


def test_host_without_time_left_gets_nothing(env):
    meta = env.layout.load_meta()
    meta["config"]["min_remaining_s"] = 1800
    env.layout.write_meta(meta)
    env.add_run("job_a")
    env.poll(2)
    # 1 h allocation started 45 min ago: 15 min left < 30 min
    hid = env.host_up(env.hosts()[0], start_ts=time.time() - 2700)
    env.poll()
    assert env.assigned(hid) == []


def test_preempted_run_is_requeued_with_a_new_run(env):
    env.add_run("job_a")
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    first = env.rec("job_a").runtime.runtime_job_id
    env.start_run(first, hid)
    env.poll()
    write_rc(env.layout, first, 0, "preempted")
    env.poll()
    rec = env.rec("job_a")
    assert rec.runtime.final_state is None
    assert rec.runtime.runtime_job_id != first and rec.runtime.attempts == 2
    assert read_run_state(env.layout, rec.runtime.runtime_job_id).status == "PENDING"


def test_preemption_budget_counts_only_unhealthy_requeues(env):
    meta = env.layout.load_meta()
    meta["config"]["max_attempts"] = 2
    env.layout.write_meta(meta)
    env.add_run("job_a")
    env.poll(2)
    env.host_up(env.hosts()[0])
    # healthy requeues (handover / wall clock / preempt) never use up the budget
    for _ in range(5):
        env.poll()
        write_rc(env.layout, env.rec("job_a").runtime.runtime_job_id, 0, "preempted")
    env.poll()
    assert env.rec("job_a").runtime.final_state is None
    # unhealthy ones do: two are allowed, the third gives up
    for _ in range(3):
        env.poll()
        write_rc(env.layout, env.rec("job_a").runtime.runtime_job_id, -1, "host_lost")
    env.poll()
    rec = env.rec("job_a")
    assert rec.runtime.final_state == "cancelled"
    assert rec.runtime.action_state["pool:requeues"] == {"preempted": 5, "host_lost": 3}


def test_timeout_is_final(env):
    env.add_run("job_a")
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    rid = env.rec("job_a").runtime.runtime_job_id
    env.start_run(rid, hid)
    write_rc(env.layout, rid, 143, "timeout")
    env.poll()
    assert env.rec("job_a").runtime.final_state == "cancelled"


def test_host_loss_requeues_the_running_run(env):
    env.add_run("job_a")
    env.poll(2)
    host = env.hosts()[0]
    hid = env.host_up(host)
    env.poll()
    rid = env.rec("job_a").runtime.runtime_job_id
    env.start_run(rid, hid)
    env.poll()
    env.fake.set_state(host.runtime.runtime_job_id, "NODE_FAIL")
    env.poll()
    assert read_run_state(env.layout, rid).reason == "host_lost"
    rec = env.rec("job_a")
    assert rec.runtime.runtime_job_id != rid and rec.runtime.final_state is None
    # the dead host's record is closed (NODE_FAIL is final for a host)
    assert env.rec(host.job_id).runtime.final_state == "cancelled"


def test_stale_supervisor_heartbeat_cancels_the_host(env):
    meta = env.layout.load_meta()
    meta["config"]["host_stale_s"] = 60
    env.layout.write_meta(meta)
    env.add_run("job_a")
    env.poll(2)
    host = env.hosts()[0]
    hid = env.host_up(host)
    env.poll()
    rid = env.rec("job_a").runtime.runtime_job_id
    env.start_run(rid, hid)
    old = time.time() - 120
    os.utime(env.layout.host_dir(hid) / "alive", (old, old))
    env.poll()
    assert read_run_state(env.layout, rid).reason == "host_lost"
    assert env.fake.get_job(host.runtime.runtime_job_id).state == "CANCELLED"


def test_assigned_but_not_started_run_returns_to_the_queue(env):
    env.add_run("job_a")
    env.poll(2)
    host = env.hosts()[0]
    hid = env.host_up(host)
    env.poll()
    rid = env.rec("job_a").runtime.runtime_job_id
    assert env.assigned(hid) == [rid]
    env.fake.set_state(host.runtime.runtime_job_id, "FAILED")
    env.poll()
    assert not (env.layout.run_dir(rid) / "assigned").exists()
    assert env.rec("job_a").runtime.runtime_job_id == rid  # same run, just queued again


def test_idle_host_is_released(env):
    meta = env.layout.load_meta()
    meta["config"]["idle_exit_s"] = 60
    meta["config"]["min_hosts"] = 1
    env.layout.write_meta(meta)
    env.poll(2)
    hid = env.host_up(env.hosts()[0], start_ts=time.time() - 30)
    env.poll()
    assert not (env.layout.host_dir(hid) / "control" / "exit").exists()
    (env.layout.host_dir(hid) / "state").write_text(f"idle {int(time.time() - 120)} 2\n")
    env.poll()
    assert (env.layout.host_dir(hid) / "control" / "exit").exists()


def test_handover_retires_the_oldest_host_and_keeps_one_pending(env):
    meta = env.layout.load_meta()
    meta["config"].update(handover=True, keep_pending=1, max_hosts_running=1)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(2)
    hosts = env.hosts()
    assert len(hosts) == 2  # one to run on, one waiting in the queue
    old = env.host_up(hosts[0], start_ts=time.time() - 2400)
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    assert env.assigned(old) == [rid]
    env.start_run(rid, old)
    env.poll()
    # the successor starts: the old host is told to preempt its run and release
    new = env.host_up(env.hosts()[1])
    env.poll()
    assert (env.layout.host_dir(old) / "control" / "exit").exists()
    assert not (env.layout.host_dir(new) / "control" / "exit").exists()
    # ... and the new idle host is NOT released for idleness while the handover runs
    (env.layout.host_dir(new) / "state").write_text(f"idle {int(time.time() - 10_000)} 2\n")
    env.poll()
    assert not (env.layout.host_dir(new) / "control" / "exit").exists()
    # a third host goes into the queue to keep one pending
    assert len([h for h in env.hosts() if h.runtime.final_state is None]) == 3
    # the old supervisor preempts: the run is requeued and goes to the new host
    write_rc(env.layout, rid, 0, "preempted")
    (env.layout.host_dir(old) / "exited").write_text("exit requested\n")
    env.poll(2)
    second = env.rec("train").runtime.runtime_job_id
    assert second != rid and env.assigned(new) == [second]


def test_requests_close_and_cancel(env):
    env.add_run("keep")
    env.add_run("drop")
    env.poll(2)
    submit_request(env.layout.root, "cancel", target="drop")
    env.poll()
    assert env.rec("drop").runtime.final_state == "cancelled"
    assert read_run_state(env.layout, env.rec("drop").runtime.runtime_job_id).status == "CANCELLED"
    assert list((env.layout.requests_dir / "done").glob("*.json"))
    # close: the queued host is cancelled, no new one is created
    submit_request(env.layout.root, "close")
    env.poll(2)
    assert env.layout.load_state()["closed"] is True
    assert all(h.runtime.final_state == "cancelled" for h in env.hosts())
    env.poll(2)
    assert all(h.runtime.final_state is not None for h in env.hosts())
    submit_request(env.layout.root, "open")
    env.poll(2)
    assert any(h.runtime.final_state is None for h in env.hosts())


def test_monitor_restart_rehydrates_pool_runs(env):
    env.add_run("job_a")
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    rid = env.rec("job_a").runtime.runtime_job_id
    env.start_run(rid, hid)
    # a fresh monitor process attaches to the session
    loop = MonitorLoop(
        env.store, slurm_client=env.slurm, show_poll_state=False, no_error_catching=True
    )
    loop.rehydrate()
    assert loop._pool.squeue() == {rid: "RUNNING"}


def test_a_young_host_is_not_handed_over_and_its_successor_waits(env):
    meta = env.layout.load_meta()
    meta["config"].update(handover=True, keep_pending=1, idle_exit_s=60, handover_min_age_s=1800)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(2)
    hosts = env.hosts()
    old = env.host_up(hosts[0], start_ts=time.time() - 300)  # 5 min into its allocation
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    env.start_run(rid, old)
    new = env.host_up(env.hosts()[1], idle_since=time.time() - 10_000)
    env.poll(2)
    # no ping-pong: the young host keeps its run, the successor waits and is not released
    assert not (env.layout.host_dir(old) / "control" / "exit").exists()
    assert not (env.layout.host_dir(new) / "control" / "exit").exists()
    # once the old host is old enough, the handover happens
    info = env.layout.host_dir(old) / "info.env"
    info.write_text(
        info.read_text().replace(
            next(line for line in info.read_text().splitlines() if line.startswith("START_TS")),
            f"START_TS={int(time.time() - 2000)}",
        )
    )
    env.poll()
    assert (env.layout.host_dir(old) / "control" / "exit").exists()


def test_block_time_newcomer_idles_as_standby_and_is_released_without_a_handover(env):
    # JUPITER 2026-11-06: two queued hosts started 3 min apart. Within the block time (the run's
    # host younger than handover_min_age_s) the newcomer must not take the run; it idles as a
    # standby and idle_exit_s releases it
    meta = env.layout.load_meta()
    meta["config"].update(
        handover=True,
        keep_pending=1,
        idle_exit_s=900,
        handover_min_age_s=3600,
        handover_release_newer=True,
    )
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(2)
    old = env.host_up(env.hosts()[0], start_ts=time.time() - 240)  # just took over the run
    env.poll()
    env.start_run(env.rec("train").runtime.runtime_job_id, old)
    new = env.host_up(env.hosts()[1])
    env.poll(2)
    exit_new = env.layout.host_dir(new) / "control" / "exit"
    assert not (env.layout.host_dir(old) / "control" / "exit").exists(), "the run was handed over"
    assert not exit_new.exists(), "the standby was released before idle_exit_s"
    # idle beyond idle_exit_s: released as idle, still no handover
    (env.layout.host_dir(new) / "state").write_text(f"idle {int(time.time()) - 1000} 4\n")
    env.poll()
    assert exit_new.exists() and "idle for" in exit_new.read_text()
    assert not (env.layout.host_dir(old) / "control" / "exit").exists()


def test_block_standby_s_zero_releases_the_newcomer_at_once(env):
    # JUPITER 2026-11-07: six block-time standbys idled 15 min each and none was used
    meta = env.layout.load_meta()
    meta["config"].update(
        handover=True,
        keep_pending=1,
        idle_exit_s=900,
        handover_min_age_s=3600,
        handover_release_newer=True,
        block_standby_s=0,
    )
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(2)
    old = env.host_up(env.hosts()[0], start_ts=time.time() - 240)
    env.poll()
    env.start_run(env.rec("train").runtime.runtime_job_id, old)
    new = env.host_up(env.hosts()[1])
    env.poll()
    exit_new = env.layout.host_dir(new) / "control" / "exit"
    assert exit_new.exists() and "standby during the block time" in exit_new.read_text()
    assert not (env.layout.host_dir(old) / "control" / "exit").exists(), "the run was handed over"


def test_an_older_host_without_the_run_is_released_when_a_newer_host_has_it(env):
    # JUPITER 2026-11-07 06:54: host024 died, host027 and host028 started, the run went to the
    # newer host028; host027 (older, no run) counted as "waiting for a handover" and idled
    meta = env.layout.load_meta()
    meta["config"].update(handover=True, keep_pending=1, idle_exit_s=3600, handover_min_age_s=21600)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(3)
    first, second = env.hosts()[:2]
    newer = env.host_up(second, start_ts=time.time() - 120)
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    assert env.assigned(newer) == [rid]
    env.start_run(rid, newer)
    older = env.host_up(first, start_ts=time.time() - 900)
    env.poll()
    exit_older = env.layout.host_dir(older) / "control" / "exit"
    assert exit_older.exists() and "no run: a newer host has it" in exit_older.read_text()
    assert not (env.layout.host_dir(newer) / "control" / "exit").exists()
    assert env.assigned(newer) == [rid]


def test_a_completing_allocation_loses_its_run_at_once(env):
    # JUPITER 2026-11-07 06:38: host024's allocation failed and sat in COMPLETING for 15 min;
    # the run was only requeued once the heartbeat went stale (host_stale_s)
    env.add_run("train")
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    env.start_run(rid, hid)
    env.poll()
    env.fake.set_state(env.hosts()[0].runtime.runtime_job_id, "COMPLETING")
    env.poll()
    assert read_run_state(env.layout, rid).status != "RUNNING"
    assert "host_lost" in (env.layout.run_dir(rid) / "rc").read_text()


def _gated_env(env, monkeypatch, estimate, host_age_s):
    """One host trains the run (started host_age_s ago, block 1 h);
    keep_pending is then raised to 1 so the pool wants a successor."""
    meta = env.layout.load_meta()
    meta["config"].update(
        handover=True,
        keep_pending=0,
        handover_min_age_s=3600,
        successor_test_start=True,
        successor_test_interval_s=0,
        successor_lead_s=900,
    )
    env.layout.write_meta(meta)
    calls = []

    def fake(layout, account):
        calls.append(account)
        return estimate[0]

    monkeypatch.setattr(PoolManager, "_sbatch_test_start", staticmethod(fake))
    env.add_run("train")
    env.poll(2)
    assert len(env.hosts()) == 1
    assert not calls, "nothing trains yet: the first host is submitted without a dry run"
    hid = env.host_up(env.hosts()[0], start_ts=time.time() - host_age_s)
    env.poll()
    env.start_run(env.rec("train").runtime.runtime_job_id, hid)
    meta["config"].update(keep_pending=1)
    env.layout.write_meta(meta)
    return calls


def test_successor_is_held_while_the_dry_run_starts_inside_the_block(env, monkeypatch):
    estimate = [time.time() + 60]  # an empty cluster: it would start at once
    calls = _gated_env(env, monkeypatch, estimate, host_age_s=60)
    env.poll(2)
    assert len(env.hosts()) == 1, "the successor must wait while it would start inside the block"
    assert calls, "the dry run was not asked"
    estimate[0] = time.time() + 5000  # the queue got long: it would start after the block
    env.poll()
    assert len(env.hosts()) == 2


def test_successor_is_submitted_when_the_dry_run_fails(env, monkeypatch):
    _gated_env(env, monkeypatch, [None], host_age_s=60)
    env.poll()
    assert len(env.hosts()) == 2


def test_successor_is_held_during_a_handover(env, monkeypatch):
    # JUPITER 2026-11-09 03:05: the handover retired the old host (still busy) before the new
    # one had the run, so no host "trained" and the gate let a successor through at once; it
    # started inside the new host's block and was released
    # the old host: 2500 s old, inside its 1 h allocation, past a 2000 s block
    calls = _gated_env(env, monkeypatch, [time.time() + 60], host_age_s=2500)
    meta = env.layout.load_meta()
    meta["config"].update(fallback_hosts=0, handover_min_age_s=2000)
    env.layout.write_meta(meta)
    env.poll(2)
    assert len(env.hosts()) == 2, "the old host's block is over: its successor is submitted"
    newer = env.host_up(env.hosts()[1])
    meta["config"].update(max_own_hosts=3)
    env.layout.write_meta(meta)
    env.poll(2)  # handover: the old host retires, the newer one takes the run
    assert (
        env.layout.host_dir(env.hosts()[0].definition.metadata["pool_host_id"]) / "control" / "exit"
    ).exists()
    assert len(env.hosts()) == 2, "a successor inside the newer host's block must be held"
    assert calls
    assert newer


def test_successor_is_submitted_once_the_block_end_is_near_whatever_the_estimate(env, monkeypatch):
    calls = _gated_env(
        env, monkeypatch, [time.time() + 60], host_age_s=3000
    )  # block ends in 10 min
    env.poll()
    assert len(env.hosts()) == 2
    assert not calls


def test_parse_test_only_start():
    from oellm_autoexp.monitor.pool import parse_test_only_start

    line = "sbatch: Job 2741234 to start at 2026-11-08T03:12:00 using 2064 processors on nodes x"
    assert parse_test_only_start(line) == time.mktime(
        time.strptime("2026-11-08T03:12:00", "%Y-%m-%dT%H:%M:%S")
    )
    assert parse_test_only_start("sbatch: error: Batch job submission failed") is None


def test_hold_runs_assigns_nothing_and_releases_a_starting_host_at_once(env):
    # JUPITER 2026-11-08: the fabric was congested for hours; stop training, keep the queue
    meta = env.layout.load_meta()
    meta["config"].update(idle_exit_s=3600, min_hosts=1)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(2)  # a host is queued
    meta["config"].update(hold_runs=True)
    env.layout.write_meta(meta)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    assert env.assigned(hid) == []
    exit_file = env.layout.host_dir(hid) / "control" / "exit"
    assert exit_file.exists() and "on hold" in exit_file.read_text()
    assert env.rec("train").runtime.final_state is None  # the job stays queued
    env.fake.set_state(env.hosts()[0].runtime.runtime_job_id, "COMPLETED")
    (env.layout.host_dir(hid) / "alive").unlink()
    n_hosts = len(env.hosts())
    env.poll(3)
    assert len(env.hosts()) == n_hosts, "no new host while the runs are on hold"
    meta["config"].update(hold_runs=False)
    env.layout.write_meta(meta)
    env.poll(3)
    second = next(
        h
        for h in env.hosts()
        if h.definition.metadata["pool_host_id"] != hid and h.runtime.runtime_job_id
    )
    new = env.host_up(env.rec(second.job_id))
    env.poll()
    assert env.assigned(new) == [env.rec("train").runtime.runtime_job_id]


def test_successor_delay_holds_back_the_pending_host(env):
    meta = env.layout.load_meta()
    meta["config"].update(handover=True, keep_pending=1, successor_delay_s=1800)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(2)
    assert len(env.hosts()) == 1  # the successor is not queued with the first host
    host = env.hosts()[0]
    env.host_up(host, start_ts=time.time() - 600)
    env.poll(2)
    assert len(env.hosts()) == 1  # running host is only 10 min old
    info = env.layout.host_dir("host001") / "info.env"
    info.write_text(
        info.read_text().replace(
            next(line for line in info.read_text().splitlines() if line.startswith("START_TS")),
            f"START_TS={int(time.time() - 2000)}",
        )
    )
    env.poll(2)
    assert len(env.hosts()) == 2


def test_surplus_queued_host_is_cancelled(env):
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=1, handover=True)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(3)
    hosts = env.hosts()
    assert len(hosts) == 2 and all(h.runtime.submitted for h in hosts)
    env.host_up(hosts[0])
    meta["config"].update(keep_pending=0)
    env.layout.write_meta(meta)
    env.poll()
    second = env.rec(hosts[1].job_id)
    assert second.runtime.final_state == "cancelled"
    assert env.fake.get_job(second.runtime.runtime_job_id).state == "CANCELLED"
    assert env.rec(hosts[0].job_id).runtime.final_state is None  # the running one is kept


def test_failed_host_starts_back_off(env, monkeypatch):
    def broken_submit(_cfg):
        raise RuntimeError("sbatch: command not found")

    monkeypatch.setattr(env.fake, "submit", broken_submit)
    env.loop.no_error_catching = (
        False  # production behaviour: a failed sbatch is logged, not raised
    )
    env.add_run("job_a")
    for _ in range(10):
        env.poll()
    # without the backoff this was one new host record per poll
    assert len(env.hosts()) <= 2
    state = env.layout.load_state()
    assert state["host_failures"] >= 1
    # sbatch works again and the backoff has passed: the next host gets submitted and counted as up
    monkeypatch.undo()
    state["last_host_created_ts"] = 0
    env.layout.write_state(state)
    env.poll(2)
    host = [h for h in env.hosts() if h.runtime.final_state is None][0]
    assert host.runtime.submitted
    env.host_up(host)
    env.poll()
    assert env.layout.load_state()["host_failures"] == 0


# ---------------------------------------------------------------- bad nodes
def test_sbatch_get_set_reach_the_rendered_header():
    from compoconf import asdict

    from oellm_autoexp.monitor.pool import sbatch_get, sbatch_set

    sb = SbatchConfig(nodes=2)
    # `exclude` is a declared field now: getattr / setattr / the rendered header agree
    sb.exclude = "a,b"
    assert asdict(sb)["exclude"] == "a,b" and sb._extras.get("exclude") is None
    # keys that are still non-strict extras: plain getattr does NOT see them
    sb._extras["signal"] = "old"
    assert getattr(sb, "signal", None) is None and sbatch_get(sb, "signal") == "old"
    setattr(sb, "signal", "shadow")  # a shadowing attribute wins on read ...
    assert sbatch_get(sb, "signal") == "shadow"
    sbatch_set(sb, "signal", "B:USR1@60")  # ... and sbatch_set is what reaches the header
    assert asdict(sb)["signal"] == "B:USR1@60" and sbatch_get(sb, "signal") == "B:USR1@60"
    sbatch_set(sb, "nodes", 4)
    assert sb.nodes == 4


def test_new_hosts_avoid_pool_and_fleet_exclusions(env, tmp_path):
    fleet = tmp_path / "fleet_exclude.txt"
    fleet.write_text("jpbo-001-01\njpbo-[002-003]-07\n")
    host = env.layout.load_host_definition()
    host.slurm = replace(host.slurm, exclude_file=str(fleet))
    from compoconf import asdict

    env.layout.host_definition.write_text(json.dumps(asdict(host)))
    env.layout.exclude_nodes.write_text("jpbo-009-09\njpbo-001-01\n")
    env.add_run("job_a")
    env.poll(2)
    script = Path(env.hosts()[0].definition.slurm.script_path).read_text()
    line = next(x for x in script.splitlines() if x.startswith("#SBATCH --exclude="))
    assert line == "#SBATCH --exclude=jpbo-001-01,jpbo-[002-003]-07,jpbo-009-09"
    # the fleet file is read when the host is CREATED: a node added later reaches the next host
    fleet.write_text("jpbo-001-01\njpbo-[002-003]-07\njpbo-004-04\n")
    env.host_up(env.hosts()[0])  # it did start (a host that never starts triggers the backoff)
    env.poll()
    env.fake.set_state(env.hosts()[0].runtime.runtime_job_id, "NODE_FAIL")
    env.poll(3)
    newest = env.hosts()[-1]
    assert "jpbo-004-04" in Path(newest.definition.slurm.script_path).read_text()


def _short_host(env, **cfg):
    meta = env.layout.load_meta()
    meta["config"].update(cfg)
    env.layout.write_meta(meta)
    env.add_run("needs2", nodes=2)
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    (env.layout.host_dir(hid) / "state").write_text(f"idle {int(time.time())} 1\n")  # a bad node
    return hid, env.layout.host_dir(hid) / "control" / "exit"


def test_a_host_that_cannot_fit_any_queued_job_is_released_once_that_lasts(env):
    # JUPITER 2026-11-05: right after a preempt, 7 nodes looked unusable for one poll and the
    # 516-node host was released at once; now only a lasting shortfall releases it
    hid, exit_file = _short_host(env, insufficient_grace_s=60.0, min_hosts=0)
    env.poll()
    assert not exit_file.exists(), "released on the first poll"
    state = env.layout.load_state()
    state["insufficient_since"][hid] -= 61.0  # the shortfall has lasted the grace period
    env.layout.write_state(state)
    env.poll()
    assert exit_file.exists() and "needs 2 node(s), 1 usable" in exit_file.read_text()
    (env.layout.host_dir(hid) / "exited").write_text("exit requested\n")
    env.poll(2)
    assert len([h for h in env.hosts() if h.runtime.final_state is None]) >= 1  # a replacement


def test_a_short_dip_in_usable_nodes_does_not_release(env):
    hid, exit_file = _short_host(env, insufficient_grace_s=60.0, min_hosts=0)
    env.poll()
    (env.layout.host_dir(hid) / "state").write_text(f"idle {int(time.time())} 2\n")  # back
    env.poll()
    assert (
        "insufficient_since" not in env.layout.load_state()
        or hid not in env.layout.load_state()["insufficient_since"]
    )
    assert not exit_file.exists()


def test_a_held_host_that_cannot_fit_is_released_after_the_grace_too(env):
    # JUPITER 2026-11-09 20:53: host075 (held by min_hosts) at 511 of 512 usable sat idle; the
    # run should move on to the next host instead, and min_hosts submits a replacement
    hid, exit_file = _short_host(env, insufficient_grace_s=60.0, min_hosts=1)
    env.poll()
    assert not exit_file.exists(), "released on the first poll"
    state = env.layout.load_state()
    state["insufficient_since"][hid] -= 61.0
    env.layout.write_state(state)
    env.poll()
    assert exit_file.exists() and "needs 2 node(s), 1 usable" in exit_file.read_text()
    (env.layout.host_dir(hid) / "exited").write_text("exit requested\n")
    env.poll(2)
    assert len([h for h in env.hosts() if h.runtime.final_state is None]) >= 1  # a replacement


def test_no_release_loop_for_a_job_bigger_than_every_host(env):
    env.add_run("huge", nodes=8)  # bypasses the enqueue check, as a changed host definition would
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll(3)
    assert not (env.layout.host_dir(hid) / "control" / "exit").exists()
    assert len(env.hosts()) == 1


# ---------------------------------------------------------------- fault scan / queued excludes
def test_restart_hooks_attribute_a_failed_pool_run_to_its_node(env, tmp_path):
    env.add_run("train", nodes=2)
    env.poll(2)
    hid = env.host_up(env.hosts()[0])
    env.poll()
    rid = env.rec("train").runtime.runtime_job_id
    host_job = env.hosts()[0].runtime.runtime_job_id
    (env.layout.run_dir(rid) / "started").write_text(
        f"host={hid}\njob={host_job}\nstep_index=1\nnodes=jpbo-001-01,jpbo-001-02\nts={int(time.time()) - 60}\n"
    )
    log = Path(env.rec("train").definition.log_path.replace("%j", rid))
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "[default0]: using world size: 8, data-parallel size: 8\n"
        "[rank5]: RuntimeError: CUDA error: uncorrectable ECC error encountered\n"
        "srun: error: jpbo-001-02: task 1: Exited with exit code 1\n"
    )
    write_rc(env.layout, rid, 1, "failed")
    excl = tmp_path / "fleet_exclude.txt"
    excl.write_text("# fleet list\n")
    out = tmp_path / "pre.out"
    env.loop._pending_restart_hooks[env.rec("train").job_id] = {
        "nccl_peer_scan": True,
        "exclude_file": str(excl),
        "pre_command": f"echo {{runtime_job_id}} {{run_id}} {{step_nodes}} > {out}",
    }
    env.loop._run_restart_hooks(env.rec("train"), rid)
    # the node whose rank logged the fault (task 1 -> second node) is excluded, with evidence
    assert "jpbo-001-02" in excl.read_text().split() and "jpbo-001-01" not in excl.read_text()
    assert f"job {host_job}" in excl.read_text()
    # ... and for the restart in the same live host: the pool's own list, read at every launch
    assert env.layout.exclude_nodes.read_text().split() == ["jpbo-001-02"]
    audit = (log.parent.parent / "nccl-peer-events.jsonl").read_text()
    assert f'"pool_run": "{rid}"' in audit
    # hooks get the HOST's SLURM job id, not the run id, plus the run's own facts
    assert out.read_text().split() == [host_job, rid, "jpbo-001-01,jpbo-001-02"]


def test_queued_successor_gets_exclusions_found_after_its_submission(env, monkeypatch):
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=1, handover=True)
    env.layout.write_meta(meta)
    env.add_run("train")
    env.poll(3)
    running, queued = env.hosts()
    env.host_up(running)
    env.poll()
    calls = []
    monkeypatch.setattr(
        env.fake, "update_excludes", lambda job_id, nodes: calls.append((job_id, nodes))
    )
    env.layout.exclude_nodes.write_text("jpbo-007-07\n")
    env.poll()
    assert calls == [(queued.runtime.runtime_job_id, "jpbo-007-07")]  # the queued one only
    assert env.rec(queued.job_id).definition.slurm.sbatch.exclude == "jpbo-007-07"
    env.poll(2)
    assert len(calls) == 1  # nothing new, no repeated scontrol calls
    env.layout.exclude_nodes.write_text("jpbo-007-07\njpbo-008-08\n")
    env.poll()
    assert calls[-1] == (queued.runtime.runtime_job_id, "jpbo-007-07,jpbo-008-08")


def test_stop_signal_of_reads_the_jobs_exit_signal():
    from oellm_autoexp.monitor.pool import stop_signal_of

    assert stop_signal_of("torchrun pretrain.py --exit-signal SIGUSR2 --save x") == "USR2"
    assert stop_signal_of("... --exit-signal=SIGUSR1\\\n") == "USR1"
    assert stop_signal_of("... --exit_signal 'SIGINT'") == "INT"
    assert stop_signal_of("torchrun pretrain.py --exit-signal-handler") == "TERM"
    assert stop_signal_of("bash -c 'echo hi'") == "TERM"


def test_check_fits_host_accepts_any_of_the_host_accounts(tmp_path):
    from oellm_autoexp.monitor.pool import sbatch_set

    host = _host_definition(tmp_path, nodes=4)
    job = _run_definition(tmp_path, tmp_path, "acc", nodes=4)
    sbatch_set(job.slurm.sbatch, "account", "ehpc533")
    sbatch_set(host.slurm.sbatch, "account", "cns144")
    assert any("account" in p for p in check_fits_host(job, host))
    assert check_fits_host(job, host, ["cns144", "ehpc533"]) == []
    assert any("account" in p for p in check_fits_host(job, host, ["cns144"]))


# ---------------------------------------------------------------- budget cut (qos_check_s)
def _budget_env(env, monkeypatch, *, update_ok=True):
    """Two host accounts (host wall 1 h); qos[account] is what sacctmgr
    reports, jobs[jid] the QOS squeue shows; returns (qos, jobs, updates)."""
    meta = env.layout.load_meta()
    meta["config"].update(
        host_accounts="acc,acc2",
        keep_pending=1,
        fallback_hosts=0,
        max_own_hosts=2,
        qos_check_s=0.001,
        capped_queued_per_account=3,
    )
    env.layout.write_meta(meta)
    qos = {"acc": ("normal", 12 * 3600.0, {"normal"}), "acc2": ("normal", 12 * 3600.0, {"normal"})}
    jobs: dict[str, str] = {}
    updates = []

    def update(jid, wall, new_qos):
        updates.append((jid, wall, new_qos))
        if update_ok and new_qos:
            jobs[jid] = new_qos
        return update_ok

    monkeypatch.setattr(PoolManager, "_qos_probe", staticmethod(lambda a, p: qos[a]))

    def job_qos(ids):
        # a job keeps the QOS it was given at submission: its account's default back then
        for r in env.hosts():
            jid = r.runtime.runtime_job_id
            if jid in ids and jid not in jobs:
                jobs[jid] = qos[r.definition.metadata.get("pool_host_account")][0]
        return {i: jobs[i] for i in ids if i in jobs}

    monkeypatch.setattr(PoolManager, "_job_qos", staticmethod(job_qos))
    monkeypatch.setattr(PoolManager, "_queued_update", staticmethod(update))
    return qos, jobs, updates


def _by_account(env):
    out: dict[str, list[str]] = {}
    for r in env.hosts():
        if r.runtime.final_state:
            continue
        acc = r.definition.metadata.get("pool_host_account")
        out.setdefault(acc, []).append(r.definition.slurm.sbatch.time)
    return out


def test_budget_cut_shortens_queued_hosts_in_place_and_queues_more_on_both_accounts(
    env, monkeypatch
):
    qos, jobs, updates = _budget_env(env, monkeypatch)
    env.add_run("train")
    env.poll(4)
    before = _by_account(env)
    assert sum(len(v) for v in before.values()) == 2, "max_own_hosts holds while uncapped"
    assert not updates
    old = [r for r in env.hosts() if r.definition.metadata.get("pool_host_account") == "acc"]
    PoolManager._job_qos([r.runtime.runtime_job_id for r in env.hosts()])  # queued as normal
    qos["acc"] = ("lowcont", 1800.0, {"lowcont"})  # acc out of budget: 30 min < the 1 h host wall
    env.poll(10)
    hosts = _by_account(env)
    assert len(hosts["acc"]) == 3 and len(hosts["acc2"]) == 3, hosts
    assert hosts["acc"] == ["0:30:00"] * 3, "the queued acc host shortened, new ones capped"
    assert hosts["acc2"] == ["01:00:00"] * 3, "an uncapped account keeps the host wall"
    assert [(u[1], u[2]) for u in updates] == [("0:30:00", "lowcont")] * len(old)
    assert all(not r.runtime.final_state for r in old), "nothing is cancelled"
    env.poll(3)
    assert len(updates) == len(old), "a moved host is not updated again"


def test_budget_cut_leaves_a_queued_host_whose_qos_is_still_allowed(env, monkeypatch):
    qos, jobs, updates = _budget_env(env, monkeypatch)
    env.add_run("train")
    env.poll(4)
    PoolManager._job_qos([r.runtime.runtime_job_id for r in env.hosts()])  # queued as normal
    qos["acc"] = ("lowcont", 1800.0, {"lowcont", "normal"})
    env.poll(3)
    assert not updates, "normal is still allowed: the queued host keeps it (and its priority)"


def test_budget_cut_failed_update_keeps_the_host_queued(env, monkeypatch, caplog):
    qos, jobs, updates = _budget_env(env, monkeypatch, update_ok=False)
    env.add_run("train")
    env.poll(4)
    old = [r for r in env.hosts() if r.definition.metadata.get("pool_host_account") == "acc"]
    PoolManager._job_qos([r.runtime.runtime_job_id for r in env.hosts()])  # queued as normal
    qos["acc"] = ("lowcont", 1800.0, {"lowcont"})
    with caplog.at_level("ERROR"):
        env.poll(2)
    assert updates and all(not env.rec(r.job_id).runtime.final_state for r in old)
    assert env.rec(old[0].job_id).definition.slurm.sbatch.time == "01:00:00"
    assert "could NOT be moved" in caplog.text


def test_format_slurm_time():
    from oellm_autoexp.monitor.pool import format_slurm_time

    assert format_slurm_time(6 * 3600) == "6:00:00"
    assert format_slurm_time(1800) == "0:30:00"
    assert format_slurm_time(86400 + 61) == "1-00:01:01"
    assert parse_slurm_time(format_slurm_time(43200)) == 43200


# --- successor admission control (successor_admission) ----------------------
def _admission_env(env, monkeypatch, estimate, host_age_s, **extra):
    """One host trains the run (started host_age_s ago, block 1 h), then
    keep_pending is raised to 1 so the pool wants a successor.

    `estimate` is a 1-element list so a test can
    change the predicted start between polls.
    """
    meta = env.layout.load_meta()
    settings = {
        "handover": True,
        "keep_pending": 0,
        "handover_min_age_s": 3600,
        "successor_admission": True,
        "successor_debounce": 1,
        "successor_wait_margin_s": 900,
        "successor_cancel_floor_s": 600,
        "successor_min_pending_s": 0,
        "successor_est_ttl_s": 0,
    }
    settings.update(extra)
    meta["config"].update(settings)
    env.layout.write_meta(meta)
    calls = []

    def fake(layout, account):
        calls.append(account)
        return estimate[0]

    monkeypatch.setattr(PoolManager, "_sbatch_test_start", staticmethod(fake))
    env.add_run("train")
    env.poll(2)
    assert len(env.hosts()) == 1, "nothing trains yet: the first host is submitted without a probe"
    hid = env.host_up(env.hosts()[0], start_ts=time.time() - host_age_s)
    env.poll()
    env.start_run(env.rec("train").runtime.runtime_job_id, hid)
    meta["config"].update(keep_pending=1)
    env.layout.write_meta(meta)
    return calls


def test_admission_submits_when_the_predicted_start_is_past_the_block(env, monkeypatch):
    # a long queue: the host would start well after the block, so it ages there for free
    _admission_env(env, monkeypatch, [time.time() + 5000], host_age_s=600)
    env.poll(2)
    assert len(env.hosts()) == 2, "a host predicted to start after the block must be submitted"


def test_admission_waits_while_the_predicted_start_is_inside_the_block(env, monkeypatch):
    # an empty cluster: it would start at once, inside the block -> pure waste
    calls = _admission_env(env, monkeypatch, [time.time() + 60], host_age_s=600)
    env.poll(3)
    assert len(env.hosts()) == 1, "a host predicted to start inside the block must not be submitted"
    assert calls, "the estimate was not asked"


def test_admission_debounces_a_single_poll_decision(env, monkeypatch):
    estimate = [time.time() + 60]  # inside the block: wait
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_debounce=2)
    estimate[0] = time.time() + 5000  # the queue got long: submit, but only after 2 polls
    env.poll()
    assert len(env.hosts()) == 1, "one poll is not enough with debounce 2"
    env.poll()
    assert len(env.hosts()) == 2


def test_admission_cancels_a_queued_host_that_would_start_inside_the_block(env, monkeypatch):
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600)
    env.poll(2)
    assert len(env.hosts()) == 2
    queued = env.hosts()[1]
    # the queue drained: it would now start inside the block, far from the handover moment
    estimate[0] = time.time() + 60
    env.poll(2)
    assert env.rec(queued.job_id).runtime.final_state == "cancelled"
    assert (env.layout.host_dir(queued.definition.metadata["pool_host_id"]) / "exited").exists(), (
        "the cancellation must be marked as intentional, not as a failed start"
    )


def test_admission_bakes_the_not_before_time_into_a_submitted_host(env, monkeypatch):
    _admission_env(env, monkeypatch, [time.time() + 5000], host_age_s=600)
    env.poll(2)
    new = env.hosts()[1]
    not_before = float(new.definition.slurm.env["AUTOEXP_NOT_BEFORE_TS"])
    run_start = float(
        (env.layout.host_dir(env.hosts()[0].definition.metadata["pool_host_id"]) / "info.env")
        .read_text()
        .split("START_TS=")[1]
        .split()[0]
    )
    assert not_before == pytest.approx(run_start + 3600, abs=2), (
        "the supervisor must give the allocation back if it starts before the block ends"
    )


def test_admission_warns_when_the_old_delay_gate_is_still_set(env, monkeypatch, caplog):
    """The knobs are live and easy to leave behind: successor_delay_s would silently suppress
    every submission the admission control wants to make."""
    _admission_env(env, monkeypatch, [time.time() + 5000], host_age_s=600, successor_delay_s=7200)
    with caplog.at_level("WARNING"):
        env.poll(2)
    assert "suppresses the submission" in caplog.text or "holds the submission back" in caplog.text
    assert len(env.hosts()) == 1, "the old delay gate still wins until it is set to 0"


def test_admission_learns_the_bias_from_a_host_that_left_the_live_cache(env, monkeypatch):
    """A host that starts and is released within one poll drops out of the live
    cache; its sample must still correct the estimate (JUPITER 2026-11-17
    22:00-22:10: four such hosts)."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600)
    env.poll(2)
    new = env.hosts()[1]
    hid = new.definition.metadata["pool_host_id"]
    state = env.layout.load_state()
    state.setdefault("admission", {})["est_at_submit"] = {hid: time.time() + 5000}
    env.layout.write_state(state)
    # the host started, was released at once, and is gone from the cache
    started = time.time()
    (env.layout.host_dir(hid) / "info.env").write_text(f"START_TS={int(started)}\n")
    (env.layout.host_dir(hid) / "exited").write_text("early start before the handover time\n")
    env.poll()
    adm = env.layout.load_state()["admission"]
    assert adm["bias_samples"], "no bias sample was taken from the host directory"
    assert adm["bias"] < -3000, f"bias {adm['bias']} does not reflect the late estimate"
    assert "retry_after" in adm, "an early start must arm the retry cool-down"


def test_admission_does_not_loop_after_an_early_start(env, monkeypatch):
    """One early start is acceptable; submit -> release -> submit is not."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600)
    env.poll(2)
    assert len(env.hosts()) == 2
    state = env.layout.load_state()
    state.setdefault("admission", {})["retry_after"] = time.time() + 600
    env.layout.write_state(state)
    # even a long queue may not trigger another submission during the cool-down
    estimate[0] = time.time() + 9000
    env.poll(3)
    assert len(env.hosts()) == 2, "a successor was submitted inside the retry cool-down"


def test_admission_never_cancels_a_host_that_has_already_started(env, monkeypatch):
    """JUPITER 2026-11-18 11:35:30: host209 was still in the queued list for
    one poll after SLURM started it, and the admission cancel killed a live
    allocation 7 s in."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600)
    env.poll(2)
    queued = env.hosts()[1]
    hid = queued.definition.metadata["pool_host_id"]
    # the supervisor is up: SLURM started this host and wrote info.env / alive
    env.host_up(queued)
    estimate[0] = time.time() + 60  # would start far inside the block
    env.poll(2)
    assert not env.rec(queued.job_id).runtime.final_state, "a live host was cancelled"
    assert not (env.layout.host_dir(hid) / "exited").exists()


def test_parked_successors_are_submitted_with_nice_and_promoted_at_the_block(env, monkeypatch):
    """successor_nice: the keep_pending hosts are submitted with --nice so they queue behind
    other work while keeping their age; at block end - promote_lead they are promoted (nice 0).
    JUPITER 2026-11-19: nice is a 1:1 reversible priority offset that resets nothing."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=2)
    env.layout.write_meta(meta)
    env.poll(3)
    hosts = env.hosts()
    assert len(hosts) >= 2, "parked successors were not submitted"
    new = hosts[-1]
    script = (
        env.layout.host_dir(new.definition.metadata["pool_host_id"]) / "host.sbatch"
    ).read_text()
    assert "--nice=100000" in script, "the parked host was submitted without --nice"
    # a parked host is never cancelled for starting too early: it is parked instead
    estimate[0] = time.time() + 60
    env.poll(2)
    assert not env.rec(new.job_id).runtime.final_state
    # block end reached (the run host is old enough): the parked host is promoted to nice 0
    info = env.layout.host_dir(env.hosts()[0].definition.metadata["pool_host_id"]) / "info.env"
    info.write_text(
        "\n".join(
            f"START_TS={int(time.time() - 4000)}" if line.startswith("START_TS") else line
            for line in info.read_text().splitlines()
        )
        + "\n"
    )
    env.poll()
    run_hid = env.hosts()[0].definition.metadata["pool_host_id"]
    promoted = [
        h
        for h in env.hosts()
        if h.definition.metadata["pool_host_id"] != run_hid
        and env.fake._nice.get(h.runtime.runtime_job_id) == 0
    ]
    assert len(promoted) == 1, f"expected exactly one unparked successor, got {len(promoted)}"
    hid_p = promoted[0].definition.metadata["pool_host_id"]
    assert (env.layout.host_dir(hid_p) / "promoted").exists()


def test_a_parked_successor_is_unparked_when_the_run_has_no_host(env, monkeypatch):
    """The host stops at its wall clock (or dies): the run has no host, so one
    parked successor must get its priority back, otherwise the run waits behind
    our own nice."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=3)
    env.layout.write_meta(meta)
    env.poll(4)
    parked = [
        h
        for h in env.hosts()
        if h.definition.metadata["pool_host_id"]
        not in {env.hosts()[0].definition.metadata["pool_host_id"]}
    ]
    assert len(parked) >= 2, "no parked successors were submitted"
    # the run's host reaches its wall clock: the supervisor preempts the run and the host goes
    run_host = env.hosts()[0]
    hid = run_host.definition.metadata["pool_host_id"]
    (env.layout.host_dir(hid) / "exited").write_text("host exit: signal USR1\n")
    (env.layout.run_dir(env.rec("train").runtime.runtime_job_id) / "rc").write_text("0 preempted\n")
    env.poll()
    promoted = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert len(promoted) == 1, f"expected exactly one unparked successor, got {len(promoted)}"
    # a second poll promotes nobody else while that candidate is still queued
    env.poll()
    promoted = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert len(promoted) == 1, "a second successor was unparked while one was already waiting"


def _probe_env(env, monkeypatch, estimate):
    """Parked successors plus a run host whose allocation ends in 50 min (time limit 1 h, host
    up for 10 min), so the transition point is 20 min away (remaining - promote_lead 1800 s)."""
    _admission_env(
        env,
        monkeypatch,
        estimate,
        host_age_s=600,
        successor_nice=100000,
        successor_probe_interval_s=0,
        successor_promote_lead_s=1800,
    )
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=2)
    env.layout.write_meta(meta)
    env.poll(3)
    run_hid = env.hosts()[0].definition.metadata["pool_host_id"]
    return [h for h in env.hosts() if h.definition.metadata["pool_host_id"] != run_hid]


def test_probe_unparks_early_when_the_estimate_is_past_the_transition(env, monkeypatch):
    """Read-only probe, no scontrol peek: the start estimated for a NEW host
    decides whether a parked successor may be unparked early."""
    parked = _probe_env(env, monkeypatch, [time.time() + 5000])  # ~83 min out, transition 20 min
    assert parked, "no parked successor to probe"
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    promoted = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert len(promoted) == 1, f"the probe did not unpark exactly one successor ({len(promoted)})"


def test_probe_leaves_successors_parked_when_the_estimate_is_too_early(env, monkeypatch):
    parked = _probe_env(env, monkeypatch, [time.time() + 60])  # starts at once -> inside the block
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    promoted = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert not promoted, "a successor was unparked although it would start inside the block"


def test_a_promoted_successor_is_parked_again_when_its_settled_start_is_too_early(env, monkeypatch):
    """A promotion whose start settles hours before the block end is a standby.

    JUPITER 2026-12-02: host264 was unparked, its start estimated 22:45 while the block ended
    02:51. The host would have held 516 nodes until the pool gave the allocation back.
    """
    estimate = [time.time() + 5000]
    parked = _probe_env(env, monkeypatch, estimate)
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    promoted = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert len(promoted) == 1, "the probe did not unpark exactly one successor"
    host = promoted[0]
    # settled, but the estimate moved to "starts at once": far inside the block
    meta = env.layout.load_meta()
    meta["config"].update(successor_early_window_s=600)  # block is 1 h: 10 min window
    env.layout.write_meta(meta)
    marker = env.layout.host_dir(host.definition.metadata["pool_host_id"]) / "promoted"
    marker.write_text(f"{time.time() - 3600:.0f}\n")
    estimate[0] = time.time() + 60
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    assert env.fake._nice.get(host.runtime.runtime_job_id) == 100000, (
        "a promoted successor whose start is too early was not parked again"
    )
    assert not marker.exists(), "the promoted marker survived the re-park"


def test_a_promoted_marker_left_by_an_outside_park_does_not_block_promotion(env, monkeypatch):
    """A park done with `scontrol update Nice` leaves the pool's marker behind.

    Trusting it suppressed every later promotion and the run waited for
    a host after the wall-clock stop (JUPITER 2026-12-02 10:14, host263
    parked at 23:33 the day before).
    """
    parked = _probe_env(env, monkeypatch, [time.time() + 5000])
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    first = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert len(first) == 1, "the probe did not unpark exactly one successor"
    parked_host = first[0]
    # an operator parks it outside the pool: nice back, marker stays
    env.fake._nice[parked_host.runtime.runtime_job_id] = 100000
    marker = env.layout.host_dir(parked_host.definition.metadata["pool_host_id"]) / "promoted"
    assert marker.exists(), "the marker was not written by the promotion"
    prio = {
        str(h.runtime.runtime_job_id): (1000.0, 100000 if h is parked_host else 0) for h in parked
    }
    # another candidate is clearly better, so the promotion goes elsewhere and the stale
    # marker of the parked host must be cleared, not re-created
    other = [h for h in parked if h is not parked_host][0]
    prio[str(other.runtime.runtime_job_id)] = (200000.0, 0)
    monkeypatch.setattr(PoolManager, "_sprio_map", staticmethod(lambda ids: prio))
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    unparked = [h for h in parked if env.fake._nice.get(h.runtime.runtime_job_id) == 0]
    assert unparked, "a stale promoted marker blocked the promotion"
    assert env.fake._nice.get(other.runtime.runtime_job_id) == 0, (
        "the promotion did not go to the better parked candidate"
    )
    assert not marker.exists(), "the stale marker was not cleared"


def test_candidate_is_chosen_by_live_priority_not_pool_submit_time(env, monkeypatch):
    """A SLURM requeue rewrites SubmitTime and resets queue age, so the host
    created first may carry the least age (JUPITER 2026-11-21: host216,
    host219).

    The unpark goes to the host with the highest (priority + nice), not
    to the oldest pool record.
    """
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=3)
    env.layout.write_meta(meta)
    env.poll(4)
    parked = [h for h in env.hosts()[1:] if h.runtime.runtime_job_id]
    assert len(parked) >= 2, "no parked successors"
    # the newest parked host has the best live priority (oldest one was "requeued")
    best = parked[-1]
    prio = {str(h.runtime.runtime_job_id): (1000.0 + i, 100000) for i, h in enumerate(parked)}
    monkeypatch.setattr(PoolManager, "_sprio_map", staticmethod(lambda ids: prio))
    state = env.layout.load_state()
    state.setdefault("admission", {})["probe_ts"] = 0
    env.layout.write_state(state)
    env.poll()
    assert env.fake._nice.get(best.runtime.runtime_job_id) == 0, (
        "the unpark did not go to the best-priority parked host"
    )


def test_a_requeue_reparked_the_promoted_host_and_unparked_the_better_one(env, monkeypatch, caplog):
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=2)
    env.layout.write_meta(meta)
    env.poll(4)
    parked = [h for h in env.hosts()[1:] if h.runtime.runtime_job_id]
    assert len(parked) >= 2
    current, better = parked[0], parked[-1]
    hid = current.definition.metadata["pool_host_id"]
    (env.layout.host_dir(hid) / "promoted").write_text("0\n")
    env.fake._nice[current.runtime.runtime_job_id] = 0
    prio = {
        str(current.runtime.runtime_job_id): (100.0, 0),
        str(better.runtime.runtime_job_id): (900.0, 100000),
    }
    monkeypatch.setattr(PoolManager, "_sprio_map", staticmethod(lambda ids: prio))
    state = env.layout.load_state()
    adm = state.setdefault("admission", {})
    adm["submit_ts"] = {str(current.runtime.runtime_job_id): "2026-11-21T18:00:00"}
    env.layout.write_state(state)
    # SLURM reports a new submit time for the promoted host -> a requeue happened
    monkeypatch.setattr(
        PoolManager, "_submit_time", staticmethod(lambda jid: "2026-11-21T18:06:54")
    )
    with caplog.at_level("WARNING"):
        env.poll()
    assert (
        "queue age was RESET" in caplog.text
        or env.fake._nice.get(better.runtime.runtime_job_id) == 0
    )


def test_a_requeue_is_detected_while_no_host_trains(env, monkeypatch, caplog):
    """Training down (run waiting for a host) is when candidates queue up -- a
    requeue then changes which host should be unparked, so the detection must
    not sit behind the "nothing trains" early return (JUPITER 2026-11-22 02:20:

    host220 was requeued while the run waited, and nothing noticed).
    """
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=2)
    env.layout.write_meta(meta)
    env.poll(3)
    parked = [h for h in env.hosts()[1:] if h.runtime.runtime_job_id]
    assert parked, "no parked successor"
    # the run's host disappears: nothing trains from now on
    run_hid = env.hosts()[0].definition.metadata["pool_host_id"]
    (env.layout.host_dir(run_hid) / "exited").write_text("host exit: signal USR1\n")
    env.fake.set_state(env.hosts()[0].runtime.runtime_job_id, "COMPLETED")
    jid = str(parked[0].runtime.runtime_job_id)
    state = env.layout.load_state()
    state.setdefault("admission", {})["submit_ts"] = {jid: "2026-11-22T01:00:00"}
    env.layout.write_state(state)
    monkeypatch.setattr(
        PoolManager, "_submit_time", staticmethod(lambda _jid: "2026-11-22T02:20:14")
    )
    with caplog.at_level("WARNING"):
        env.poll(2)
    assert "queue age was RESET" in caplog.text, (
        "the requeue went unnoticed while training was down"
    )


def test_rebalance_switches_when_the_promoted_host_is_clearly_worse(env, monkeypatch):
    """A requeue that happened before the monitor's first poll leaves no
    submit-time change to detect, yet the promoted host may already be the
    worst candidate."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=2, successor_rebalance_margin=2000)
    env.layout.write_meta(meta)
    env.poll(3)
    parked = [h for h in env.hosts()[1:] if h.runtime.runtime_job_id]
    assert len(parked) >= 2, "need a promoted and a parked successor"
    cur, better = parked[0], parked[-1]
    (env.layout.host_dir(cur.definition.metadata["pool_host_id"]) / "promoted").write_text("0\n")
    env.fake._nice[cur.runtime.runtime_job_id] = 0
    prio = {
        str(cur.runtime.runtime_job_id): (100.0, 0),
        str(better.runtime.runtime_job_id): (5000.0, 100000),
    }
    monkeypatch.setattr(PoolManager, "_sprio_map", staticmethod(lambda ids: prio))
    env.poll()
    assert env.fake._nice.get(better.runtime.runtime_job_id) == 0, (
        "the better host was not unparked"
    )
    assert env.fake._nice.get(cur.runtime.runtime_job_id) == 100000, "the worse host was not parked"


def test_rebalance_never_switches_on_a_missing_priority_entry(env, monkeypatch):
    """Sprio can miss a job (hiccup); a missing entry used to look like
    priority 0, which made a switch look 354k points better when the hosts were
    within 35 (JUPITER 2026-11-22 11:41)."""
    estimate = [time.time() + 5000]
    _admission_env(env, monkeypatch, estimate, host_age_s=600, successor_nice=100000)
    meta = env.layout.load_meta()
    meta["config"].update(keep_pending=2, successor_rebalance_margin=2000)
    env.layout.write_meta(meta)
    env.poll(3)
    parked = [h for h in env.hosts()[1:] if h.runtime.runtime_job_id]
    assert len(parked) >= 2
    cur, other = parked[0], parked[-1]
    (env.layout.host_dir(cur.definition.metadata["pool_host_id"]) / "promoted").write_text("0\n")
    env.fake._nice[cur.runtime.runtime_job_id] = 0
    # the promoted host has no entry at all
    prio = {str(other.runtime.runtime_job_id): (5000.0, 100000)}
    monkeypatch.setattr(PoolManager, "_sprio_map", staticmethod(lambda ids: prio))
    env.poll()
    assert env.fake._nice.get(other.runtime.runtime_job_id) != 0, (
        "switched although the promoted host's priority was unknown"
    )
