"""The OpenTofu deployment evaluated, not only validated (T5.5 readiness). Needs MEDWEAVE_TOFU_BIN.

`tofu validate` does not evaluate locals for a stage, so these tests ask `tofu console` (no provider call,
no credentials) for the values a plan would use: the peering pairs of each stage, the refusal of a stage
without pinned zones and AMIs, and the rendered first-boot script, which must parse and must set the
on-host deadline before anything else.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

TOFU = os.environ.get("MEDWEAVE_TOFU_BIN", "")
ROOT = Path(__file__).resolve().parents[3] / "infra" / "tofu" / "deployment"
pytestmark = pytest.mark.skipif(not TOFU, reason="needs MEDWEAVE_TOFU_BIN (an OpenTofu binary)")
PINS = {"ami_ids": '{a="ami-00000000",b="ami-00000000",c="ami-00000000",d="ami-00000000",w="ami-00000000"}',
        "availability_zone_ids": '{a="z1",b="z1",c="z1",d="z1",w="z1"}'}  # fmt: skip


@pytest.fixture(scope="module", autouse=True)
def initialized():
    """One `init -backend=false` (modules and the locked provider); the stages differ only in variables."""
    subprocess.run([TOFU, f"-chdir={ROOT}", "init", "-backend=false", "-input=false", "-no-color", "-var-file=full-4r.tfvars"],
                   check=True, capture_output=True)  # fmt: skip


def console(stage: str, expression: str, pins: dict[str, str] | None = PINS) -> subprocess.CompletedProcess:
    variables = ["-var", "run_id=render", "-var", "expires_at=2026-12-02T00:00:00Z", "-var", "owner=render", "-var", "alert_email=render@example.invalid"]
    for name, value in (pins or {"ami_ids": "{}", "availability_zone_ids": "{}"}).items():
        variables += ["-var", f"{name}={value}"]
    return subprocess.run([TOFU, f"-chdir={ROOT}", "console", "-no-color", f"-var-file={stage}.tfvars", *variables],
                          check=False, input=expression + "\n", capture_output=True, text=True)  # fmt: skip


BOOT = 'templatefile("../modules/node/bootstrap.sh.tftpl", {site="inst-1", role="hospital", private_bucket="mw-x-inst-1-pv-a", max_runtime_minutes=180})'


@pytest.fixture(scope="module")
def evaluated() -> dict[str, dict]:
    """Each stage evaluated once (a console call loads the provider schema, which takes most of a minute)."""
    values = {}
    for stage in ("smoke-2r", "full-4r"):
        result = console(stage, f"jsonencode({{pairs = sort(keys(local.pairs)), boot = {BOOT}}})")
        assert result.returncode == 0, result.stderr
        values[stage] = json.loads(json.loads(result.stdout.strip()))
    return values


@pytest.mark.parametrize("stage, links", [("smoke-2r", ["a-b"]), ("full-4r", ["a-b", "a-c", "a-d", "a-w", "b-c", "b-d", "b-w", "c-d", "c-w", "d-w"])])
def test_each_stage_peers_every_hospital_pair_and_the_witness_with_hospitals_only(evaluated, stage, links):
    assert evaluated[stage]["pairs"] == links


def test_a_stage_without_pinned_zones_and_amis_is_refused():
    result = console("smoke-2r", "module.node", pins=None)
    assert "var.availability_zone_ids is empty map" in result.stderr + result.stdout


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_the_first_boot_script_parses_and_sets_the_deadline_before_anything_else(evaluated, tmp_path):
    body = evaluated["smoke-2r"]["boot"]
    script = tmp_path / "boot.sh"
    script.write_text(body, newline="\n")
    assert subprocess.run(["bash", "-n", script.name], check=False, cwd=tmp_path, capture_output=True).returncode == 0
    commands = [line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert commands.index("echo $(( $(date +%s) + 180 * 60 )) > /etc/medweave-deadline") < commands.index("apt-get update -q")
    assert "systemctl enable --now medweave-deadline.timer" in commands
