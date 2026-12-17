"""Starting, following and stopping one coordinator run as a child process."""

import json
import sys
import time

import pytest

from console.runs import (
    Busy,
    RunLauncher,
    Unavailable,
    coordinator_command,
    leader_mismatch,
    read_report,
)

WRITE_AND_EXIT = "import sys, json; open(sys.argv[1], 'w').write(json.dumps({'kind': 'done'}) + '\\n')"
SLEEP = "import time; time.sleep(60)"


def launcher(tmp_path, script: str) -> RunLauncher:
    return RunLauncher(tmp_path, lambda report: [sys.executable, "-c", script, str(report)])


def wait_for(launcher: RunLauncher, states: set[str], seconds: float = 20.0) -> dict:
    deadline = time.time() + seconds
    while time.time() < deadline:
        status = launcher.status()
        if status["state"] in states:
            return status
        time.sleep(0.05)
    raise AssertionError(f"still {launcher.status()['state']}")


def test_idle_before_any_run(tmp_path):
    assert launcher(tmp_path, SLEEP).status() == {"state": "idle", "events": [], "can_start": True, "reason": None}


def test_a_finished_run_reports_its_events(tmp_path):
    run = launcher(tmp_path, WRITE_AND_EXIT)
    run.start()
    status = wait_for(run, {"finished", "failed"})
    assert status["state"] == "finished" and status["returncode"] == 0
    assert status["events"] == [{"kind": "done"}]


def test_a_failing_run_is_failed(tmp_path):
    run = launcher(tmp_path, "raise SystemExit(2)")
    run.start()
    assert wait_for(run, {"finished", "failed"})["state"] == "failed"


def test_one_run_at_a_time_and_stop(tmp_path):
    run = launcher(tmp_path, SLEEP)
    run.start()
    with pytest.raises(Busy):
        run.start()
    run.stop()
    assert wait_for(run, {"stopped", "failed", "finished"})["state"] == "stopped"
    with pytest.raises(RuntimeError):
        run.stop()


def test_report_reading_skips_a_half_written_line(tmp_path):
    report = tmp_path / "r.jsonl"
    report.write_text(json.dumps({"kind": "leader"}) + "\n" + '{"kind": "mani', encoding="utf-8")
    assert read_report(report) == [{"kind": "leader"}]
    assert read_report(tmp_path / "missing.jsonl") == []


def test_command_runs_the_coordinator_with_the_hosts_records(tmp_path):
    command = coordinator_command("py", tmp_path / "d.json", tmp_path / "h.json", tmp_path / "r.jsonl")
    assert command[:3] == ["py", "-m", "coordinator.agent.coordinator_main"]
    assert command[command.index("--deployment") + 1] == str(tmp_path / "d.json")
    assert command[command.index("--report") + 1] == str(tmp_path / "r.jsonl")


def test_a_console_off_the_leader_host_cannot_start_and_says_why(tmp_path):
    reason = leader_mismatch("inst-3", "inst-1")
    assert reason == "the coordinator for this deployment runs on inst-3; this console is on inst-1"
    assert leader_mismatch("inst-1", "inst-1") is None
    run = RunLauncher(tmp_path, lambda report: [sys.executable, "-c", "pass"], unavailable=reason)
    assert run.status()["can_start"] is False and run.status()["reason"] == reason
    with pytest.raises(Unavailable):
        run.start()
    assert not (tmp_path / "runs").exists()
