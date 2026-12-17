"""P2: the teardown watchdog. Started *before* `tofu apply`; at the deadline it destroys the stage, whatever
happened to the run in between, and then asks the inventory whether anything is left.

    python -m experiments.distributed.teardown_watchdog --stage smoke-2r --run <run_id> --minutes 180 \
        --var-file <pins.tfvars.json> --var-file <run.tfvars.json> --profile <deploy profile> --log <path>

It does not depend on the launcher, the training processes or the operator's shell: once started it only
sleeps on the wall clock (so a laptop that wakes after the deadline destroys at once), runs
`tofu destroy`, and runs `aws_inventory` for the stage's regions. Destroy is idempotent, so firing after
the operator already tore down is harmless. Both steps are retried with growing waits, because the
tagging API keeps listing resources for a while after they are deleted. If neither attempt comes back
clean it says so in the log and exits 2: a person has to look.

`tofu` runs in the stage's workspace (`TF_WORKSPACE`), the one the runbook applies in. Everything is
checked when it starts, not at the deadline: the tofu binary, the variable files, the
budget e-mail in `TF_VAR_alert_email` (never written to the log), and a deadline within the 6-hour
expiry. The log is JSON lines; tofu's own output goes to `<log>.tofu`.

If this process does not survive (the laptop is off, the session expired), the hosts still power off at
first boot + `max_runtime_minutes` and terminate themselves; the network, buckets and keys left behind
are listed by the inventory and cost cents (docs/distributed/aws-readiness.md, section 7).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.distributed.aws_preflight import CATALOG, STAGES

ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENT = ROOT / "infra" / "tofu" / "deployment"
EXPIRY_MINUTES = 360

Runner = Callable[[list[str]], int]
Log = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class Watch:
    deadline: float
    destroy: list[str]
    inventory: list[str]
    attempts: int = 3
    first_wait_s: float = 120.0


def commands(stage: str, run_id: str, tofu: str, var_files: list[str], profile: str | None) -> tuple[list[str], list[str]]:
    destroy = [tofu, f"-chdir={DEPLOYMENT}", "destroy", "-auto-approve", "-input=false", "-no-color",
               f"-var-file={stage}.tfvars", *(f"-var-file={Path(f).resolve()}" for f in var_files)]  # fmt: skip
    regions = [CATALOG[key][0] for key in STAGES[stage]]
    inventory = [sys.executable, "-m", "experiments.distributed.aws_inventory", "--run", run_id, "--regions", *regions]
    return destroy, inventory + (["--profile", profile] if profile else [])


def problems(watch: Watch, var_files: list[str], now: float, env: dict[str, str]) -> list[str]:
    """What would make the deadline fail, found now rather than three hours from now."""
    found = [] if shutil.which(watch.destroy[0]) else [f"no tofu binary at {watch.destroy[0]}"]
    found += [f"missing {path}" for path in var_files if not Path(path).exists()]
    if not env.get("TF_VAR_alert_email"):
        found.append("TF_VAR_alert_email is not set (destroy needs every variable apply had)")
    if not 0 < watch.deadline - now <= EXPIRY_MINUTES * 60:
        found.append(f"the deadline must be in the next {EXPIRY_MINUTES} minutes")
    return found


def wait_until(deadline: float, clock: Callable[[], float], sleep: Callable[[float], None], step_s: float = 30.0) -> None:
    while (left := deadline - clock()) > 0:
        sleep(min(step_s, left))


def tear_down(watch: Watch, run: Runner, clock: Callable[[], float], sleep: Callable[[float], None], log: Log) -> int:
    wait_until(watch.deadline, clock, sleep)
    log({"event": "deadline", "late_s": round(clock() - watch.deadline)})
    for attempt in range(1, watch.attempts + 1):
        destroyed = run(watch.destroy) == 0
        clean = run(watch.inventory) == 0
        log({"event": "attempt", "attempt": attempt, "destroy_ok": destroyed, "inventory_clean": clean})
        if destroyed and clean:
            log({"event": "clean"})
            return 0
        if attempt < watch.attempts:
            sleep(watch.first_wait_s * attempt)
    log({"event": "not clean", "action": "run tofu destroy and aws_inventory by hand; see <log>.tofu"})
    return 2


def file_log(path: Path) -> Log:
    def write(record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"at": datetime.now(UTC).isoformat(timespec="seconds"), **record}) + "\n")

    return write


TOFU_VARIABLES = ("alert_email",)  # passed only through the environment, never in a file


def operator_env(environ: Mapping[str, str]) -> dict[str, str]:
    """A copy of `environ` in which each variable in `TOFU_VARIABLES` has the exact name tofu matches.

    Windows `os.environ` upper-cases every name, so `TF_VAR_alert_email` arrives as `TF_VAR_ALERT_EMAIL`:
    a plain-dict lookup misses it, and tofu, which matches the part after `TF_VAR_` exactly, would not see it.
    """
    env = dict(environ)
    for name in TOFU_VARIABLES:
        wanted = f"TF_VAR_{name}"
        spellings = [key for key in env if key.upper() == wanted.upper()]
        if spellings:
            value = env.get(wanted, env[spellings[0]])
            for key in spellings:
                del env[key]
            env[wanted] = value
    return env


def runner_env(base: dict[str, str], stage: str, profile: str | None) -> dict[str, str]:
    """The stage's workspace is pinned: destroy in the default workspace would find no state and remove nothing."""
    return base | {"TF_WORKSPACE": stage} | ({"AWS_PROFILE": profile} if profile else {})


def subprocess_runner(output: Path, env: dict[str, str]) -> Runner:

    def run(command: list[str]) -> int:
        with output.open("a", encoding="utf-8") as handle:
            handle.write(f"\n$ {' '.join(command)}\n")
            handle.flush()
            return subprocess.run(command, check=False, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode

    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Destroy a MedWeave stage at its deadline, then verify nothing is left")
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--minutes", type=int, required=True, help="from now; start this before tofu apply")
    parser.add_argument("--var-file", action="append", default=[], help="the same extra variable files apply used")
    parser.add_argument("--tofu", default=os.environ.get("MEDWEAVE_TOFU_BIN", "tofu"))
    parser.add_argument("--profile")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)

    destroy, inventory = commands(args.stage, args.run, args.tofu, args.var_file, args.profile)
    now = time.time()
    watch = Watch(deadline=now + args.minutes * 60, destroy=destroy, inventory=inventory)
    log = file_log(args.log)
    env = operator_env(os.environ)
    found = problems(watch, args.var_file, now, env)
    log({"event": "refused" if found else "armed", "stage": args.stage, "run": args.run, "problems": found,
         "deadline": datetime.fromtimestamp(watch.deadline, UTC).isoformat(timespec="seconds"),
         "destroy": destroy, "inventory": inventory})  # fmt: skip
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    runner = subprocess_runner(args.log.with_name(args.log.name + ".tofu"), runner_env(env, args.stage, args.profile))
    return tear_down(watch, runner, time.time, time.sleep, log)


if __name__ == "__main__":
    sys.exit(main())
