"""The teardown watchdog: it fires at the deadline whatever the run did, retries until the inventory is
clean, says so when it never is, and refuses to arm when the deadline could not work."""

import itertools

from experiments.distributed import teardown_watchdog as wd


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def watch(**kwargs) -> wd.Watch:
    return wd.Watch(deadline=1000.0 + 180 * 60, destroy=["tofu", "destroy"], inventory=["inventory"], **kwargs)


def scripted(codes: dict[str, list[int]], clock: Clock, calls: list):
    def run(command: list[str]) -> int:
        calls.append((command[-1], clock()))
        return codes[command[-1]].pop(0)

    return run


def test_it_destroys_at_the_deadline_and_not_before():
    clock, calls, log = Clock(), [], []
    code = wd.tear_down(watch(), scripted({"destroy": [0], "inventory": [0]}, clock, calls), clock, clock.sleep, log.append)
    assert code == 0
    assert calls == [("destroy", 1000.0 + 180 * 60), ("inventory", 1000.0 + 180 * 60)]
    assert [r["event"] for r in log] == ["deadline", "attempt", "clean"]


def test_a_laptop_that_wakes_after_the_deadline_destroys_at_once():
    clock, calls = Clock(now=1000.0 + 200 * 60), []
    wd.tear_down(watch(), scripted({"destroy": [0], "inventory": [0]}, clock, calls), clock, clock.sleep, [].append)
    assert calls[0] == ("destroy", 1000.0 + 200 * 60)


def test_resources_still_listed_after_destroy_are_retried_until_clean():
    clock, calls, log = Clock(), [], []
    run = scripted({"destroy": [1, 0, 0], "inventory": [1, 1, 0]}, clock, calls)
    assert wd.tear_down(watch(first_wait_s=60), run, clock, clock.sleep, log.append) == 0
    destroys = [at for name, at in calls if name == "destroy"]
    assert [b - a for a, b in itertools.pairwise(destroys)] == [60, 120]
    assert [(r["destroy_ok"], r["inventory_clean"]) for r in log if r["event"] == "attempt"] == [(False, False), (True, False), (True, True)]


def test_a_destroy_that_reports_success_is_not_trusted_without_the_inventory():
    clock, log = Clock(), []
    run = scripted({"destroy": [0, 0, 0], "inventory": [1, 1, 1]}, clock, [])
    assert wd.tear_down(watch(), run, clock, clock.sleep, log.append) == 2
    assert log[-1]["event"] == "not clean"


def test_it_refuses_to_arm_when_the_deadline_could_not_work(tmp_path):
    pins = tmp_path / "pins.tfvars.json"
    pins.write_text("{}")
    tofu = tmp_path / "tofu.exe"
    tofu.touch(mode=0o700)
    good = wd.Watch(deadline=1000.0 + 180 * 60, destroy=[str(tofu)], inventory=[])
    assert wd.problems(good, [str(pins)], 1000.0, {"TF_VAR_alert_email": "x"}) == []
    found = wd.problems(wd.Watch(deadline=1000.0 + 400 * 60, destroy=[str(tmp_path / "none")], inventory=[]),
                        [str(tmp_path / "gone.json")], 1000.0, {})  # fmt: skip
    assert len(found) == 4


def test_the_commands_cover_exactly_the_stage_and_carry_the_profile():
    destroy, inventory = wd.commands("smoke-2r", "s1", "tofu", ["pins.json"], "deploy")
    assert destroy[2:4] == ["destroy", "-auto-approve"] and "-var-file=smoke-2r.tfvars" in destroy
    assert inventory[inventory.index("--regions") + 1:inventory.index("--profile")] == ["ap-south-1", "ap-southeast-1"]
    assert inventory[-2:] == ["--profile", "deploy"]


def test_destroy_runs_in_the_stage_workspace_with_the_deploy_profile():
    env = wd.runner_env({"PATH": "p", "TF_WORKSPACE": "default"}, "smoke-2r", "deploy")
    assert env == {"PATH": "p", "TF_WORKSPACE": "smoke-2r", "AWS_PROFILE": "deploy"}


def test_an_upper_cased_windows_environment_still_arms_and_reaches_tofu(tmp_path):
    # Windows os.environ upper-cases every name; tofu matches the part after TF_VAR_ exactly.
    tofu = tmp_path / "tofu.exe"
    tofu.touch(mode=0o700)
    env = wd.operator_env({"PATH": "p", "TF_VAR_ALERT_EMAIL": "x"})
    watch = wd.Watch(deadline=1000.0 + 180 * 60, destroy=[str(tofu)], inventory=[])
    assert wd.problems(watch, [], 1000.0, env) == []
    assert wd.runner_env(env, "full-4r", None) == {"PATH": "p", "TF_VAR_alert_email": "x", "TF_WORKSPACE": "full-4r"}
