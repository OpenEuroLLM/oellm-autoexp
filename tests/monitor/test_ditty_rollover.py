"""Ditty rollover stops only after the configured final checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from oellm_autoexp.config.loader import load_config_reference
from oellm_autoexp.config.schema import ConfigSetup
from oellm_autoexp.monitor.conditions import NotConditionConfig
from oellm_autoexp.monitor.loop import JobFileStore, JobRecord, JobRuntime, MonitorLoop
from oellm_autoexp.monitor.submission import LocalJobConfig


class FakeClient:
    def __init__(self, status: str) -> None:
        self.status = status
        self.submissions = 0
        self.cancelled: list[str] = []
        self.removed: list[str] = []

    def squeue(self) -> dict[str, str]:
        return {"1001": self.status}

    def submit(self, definition: LocalJobConfig) -> str:
        self.submissions += 1
        return f"100{self.submissions + 1}"

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)

    def remove(self, job_id: str) -> None:
        self.removed.append(job_id)


@pytest.fixture(scope="module")
def production_config():
    config_dir = Path(__file__).resolve().parents[2] / "config"
    setup = ConfigSetup(
        config_name="experiments/ditty_4b_lumi",
        config_dir=str(config_dir),
        # Production intentionally requires the user to set the peak LR.
        overrides=["backend.megatron.lr=0.0006"],
    )
    return load_config_reference(config_setup=setup)


@pytest.mark.parametrize("status", ["COMPLETED", "TIMEOUT"])
@pytest.mark.parametrize("final_checkpoint", [False, True])
def test_ditty_rollover_stops_only_at_final_checkpoint(
    tmp_path: Path, production_config, status: str, final_checkpoint: bool
) -> None:
    target = production_config.backend.megatron.train_iters
    assert target == 894070
    log_path = tmp_path / "slurm-1001.log"
    iteration = target if final_checkpoint else target - 1
    log_path.write_text(
        f"after training is done\n"
        f"successfully saved checkpoint from iteration {iteration:7d} to checkpoints\n"
    )

    policy = production_config.job
    final_marker = replace(
        policy.finish_condition,
        command=policy.finish_condition.command.replace(str(policy.base_output_dir), str(tmp_path)),
    )
    rollover_event = next(event for event in policy.state_events if event.transition[1] == status)
    assert isinstance(rollover_event.condition, NotConditionConfig)
    rollover_event = replace(
        rollover_event,
        condition=replace(rollover_event.condition, condition=final_marker),
    )
    definition = LocalJobConfig(
        name="ditty",
        command=["true"],
        log_path=str(log_path),
        finish_condition=final_marker,
        state_events=[rollover_event],
    )
    store = JobFileStore(tmp_path / "state")
    store.upsert(
        JobRecord(
            job_id="ditty",
            definition=definition,
            runtime=JobRuntime(
                submitted=True,
                runtime_job_id="1001",
                attempts=1,
                last_status="RUNNING",
            ),
        )
    )
    client = FakeClient(status)
    monitor = MonitorLoop(store, local_client=client, show_poll_state=False)

    monitor.observe_once()

    record = store.load_all(include_finished=True)[0]
    if final_checkpoint:
        assert record.runtime.final_state == "finished"
        assert client.submissions == 0
        assert client.cancelled == []
    else:
        assert record.runtime.final_state is None
        assert record.runtime.runtime_job_id == "1002"
        assert record.runtime.attempts == 2
        assert client.submissions == 1
        assert client.cancelled == ["1001"]
    assert client.removed == ["1001"]
