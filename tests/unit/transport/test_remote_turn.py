"""The two-region smoke's local rehearsal (T5.5 readiness): owner and provider in separate processes.

Each process gets only its own `site_bundle`; the provider binds 127.0.0.3, not the default loopback
address. The turn must equal the in-process reference, and each process's `open` audit must stay
inside its own bundle and output.
"""

import json
import socket
import sys

import pytest
import torch

from experiments.distributed.remote_turn import (
    SmokeConfig,
    compare,
    local,
    max_abs_delta,
    tensors,
)
from experiments.distributed.site_bundle import write_bundle


def can_bind(address: str) -> bool:
    try:
        with socket.socket() as probe:
            probe.bind((address, 0))
        return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), "--site", "inst-1", "--site", "inst-2")


def test_a_bundle_holds_the_site_s_own_key_and_shard_only(tmp_path, provisioned_data_dir, certs):
    listing = write_bundle(certs, provisioned_data_dir, "inst-1", tmp_path)
    assert sorted(listing) == [
        "certs/ca.crt", "certs/sites/inst-1.crt", "certs/sites/inst-1.key",
        "data/pathmnist/partition-seed0/inst-1.npz", "data/pathmnist/partition-seed0/manifest.json",
    ]  # fmt: skip
    on_disk = sorted(p.relative_to(tmp_path / "inst-1").as_posix() for p in (tmp_path / "inst-1").rglob("*") if p.is_file())
    assert on_disk == sorted([*listing, "bundle.json"])  # no ca.key, no server pair, no other site's files


def test_state_deltas_are_taken_over_every_nested_tensor():
    left = {"head": {"w": torch.zeros(2)}, "optimizer": {"state": [torch.ones(1)]}}
    right = {"head": {"w": torch.tensor([0.0, 0.5])}, "optimizer": {"state": [torch.ones(1)]}}
    assert sorted(tensors(left)) == ["/head/w", "/optimizer/state/0"]
    assert max_abs_delta(left, right) == 0.5
    assert max_abs_delta(left, {"head": {"w": torch.zeros(2)}}) == float("inf")  # different tensor sets


@pytest.mark.skipif(sys.platform != "win32" and not can_bind("127.0.0.3"), reason="this host cannot bind 127.0.0.3")
def test_a_remote_turn_matches_the_reference_and_each_process_reads_only_its_own_bundle(tmp_path, provisioned_data_dir, certs):
    config = SmokeConfig(run_id="smoke-test", batches=3, batch_size=4, threads=1, warmup=1, rtt_samples=3, rpc_timeout=20.0)
    result = local(config, certs, provisioned_data_dir, tmp_path)

    assert result["exit_codes"] == {"owner": 0, "provider": 0} and result["failures"] == []
    assert result["provider_address"].startswith("127.0.0.3:")
    assert result["update"]["identical"] and result["private"]["identical"] and result["passed"]
    assert result["isolated"], result["isolation"]
    provider_opened = result["isolation"]["provider"]["opened"]
    assert provider_opened and not [p for p in provider_opened if "/data/" in p]  # a provider never opens data
    assert any(p.endswith("/inst-1.npz") for p in result["isolation"]["owner"]["opened"])

    owner = json.loads((tmp_path / "out" / "inst-1" / "owner.json").read_text())
    assert owner["rtt_ms"]["samples"] == 3 and owner["channel_setup_ms"] > 0
    assert owner["latency_ms"]["forward"]["samples"] == 2 and owner["bytes_per_batch"]["owner_to_provider"]["messages"] == 2
    assert compare(tmp_path / "out" / "inst-1", tmp_path / "out" / "inst-2")["passed"]
