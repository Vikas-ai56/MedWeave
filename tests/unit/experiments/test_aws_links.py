import json
from pathlib import Path

import torch

from experiments.distributed.aws_run import links
from experiments.distributed.aws_run.ops import HOSPITALS, as_bash


class FakeRegion:
    def __init__(self, hospital: str) -> None:
        self.hospital, self.reached = hospital, False

    def location(self) -> str:
        self.reached = True
        return f"s3://{self.hospital}-sh@region-{self.hospital}"


def test_every_ordered_hospital_pair_runs_once_and_no_host_has_two_roles_in_a_slot() -> None:
    pairs = [pair for slot in links.slots() for pair in slot]
    assert len(pairs) == 12
    assert set(pairs) == {(a, b) for a in HOSPITALS for b in HOSPITALS if a != b}
    for slot in links.slots():
        hosts = [host for pair in slot for host in pair]
        assert len(hosts) == len(set(hosts)) == 4


def test_two_reached_regions_are_refused_for_their_count() -> None:
    stores = [FakeRegion("inst-1"), FakeRegion("inst-2")]
    result = links.publication_attempt("g1-links", stores)
    assert result["refused"] is True
    assert "needs at least 3 hospital regions" in result["reason"]
    assert all(store.reached for store in stores)
    assert result["locations"] == ["s3://inst-1-sh@region-inst-1", "s3://inst-2-sh@region-inst-2"]


def test_three_regions_are_not_refused() -> None:
    result = links.publication_attempt("g1-links", [FakeRegion(h) for h in ("inst-1", "inst-2", "inst-3")])
    assert result["refused"] is False


def test_the_smoke_config_is_the_readiness_turn() -> None:
    config = links.config("inst-3", "inst-1")
    assert (config.owner, config.provider, config.batches, config.rtt_samples, config.warmup) == ("inst-3", "inst-1", 60, 50, 3)
    assert config.run_id == links.RUN


def test_host_scripts_run_under_bash_and_name_the_pair() -> None:
    nodes = {h: {"private_ip": f"10.{i}.1.5", "private_bucket": f"pv-{h}", "shared_bucket": f"sh-{h}", "region": f"r-{h}"}
             for i, h in enumerate((*HOSPITALS, "witness-w"))}  # fmt: skip
    own = links.own_script("inst-1", "inst-2", nodes["inst-2"]["private_ip"], "pv-inst-1", "r-inst-1")
    assert "--provider 10.1.1.5:7443" in own and "records/g1-links/inst-1--inst-2.owner.json" in own
    assert "--audit-root /opt/medweave/site" in links.provide_script("inst-1", "inst-2")
    publication = links.publication_script("inst-1", "inst-2", nodes)
    assert "--site inst-1=sh-inst-1@r-inst-1 --site inst-2=sh-inst-2@r-inst-2" in publication
    assert "10.4.1.5" in links.witness_script(nodes, "pv-inst-1", "r-inst-1", "inst-1")
    for script in (own, publication):
        as_bash(script)


def write_pair(root: Path, owner: str, provider: str, *, same: bool = True, provider_data: bool = False) -> None:
    pair = links.pair_id(owner, provider)
    reference = {"w": torch.ones(2)}
    update = reference if same else {"w": torch.zeros(2)}
    owner_dir, provider_dir = root / owner, root / provider
    owner_dir.mkdir(parents=True, exist_ok=True), provider_dir.mkdir(parents=True, exist_ok=True)
    torch.save(reference, owner_dir / f"{pair}.reference-update.pt")
    torch.save(update, provider_dir / f"{pair}.provider-update.pt")
    fp = "a" * 64
    owner_record = {
        "site": owner, "config": {"batches": 60}, "config_digest": "c", "failures": [], "retries": 0, "turn_seconds": 12.0,
        "rtt_ms": {"p50": 80.0}, "channel_setup_ms": 400.0,
        "latency_ms": {"forward": {"p50": 120.0, "p95": 130.0}, "backward": {"p50": 140.0, "p95": 150.0}},
        "bytes_per_batch": {"owner_to_provider": {"message_bytes": 3_211_443, "tensor_bytes": 3_211_264},
                            "provider_to_owner": {"message_bytes": 3_211_439, "tensor_bytes": 3_211_264}},
        "private": {"identical": True, "max_abs_delta": 0.0},
        "reference": {"update_fingerprint": fp},
        "audit": [f"/opt/medweave/site/certs/sites/{owner}.crt", "/opt/medweave/site/data/pathmnist/partition-seed0/manifest.json",
                  f"/opt/medweave/site/data/pathmnist/partition-seed0/{owner}.npz"],
    }  # fmt: skip
    provider_record = {
        "site": provider, "config_digest": "c", "failures": [], "update_fingerprint": fp if same else "b" * 64,
        "compute_ms": {"forward": {"p50": 20.0, "p95": 25.0}, "backward": {"p50": 30.0, "p95": 35.0}},
        "audit": [f"/opt/medweave/site/certs/sites/{provider}.crt"] + (["/opt/medweave/site/data/x.npz"] if provider_data else []),
    }  # fmt: skip
    (owner_dir / f"{pair}.owner.json").write_text(json.dumps(owner_record))
    (provider_dir / f"{pair}.provider.json").write_text(json.dumps(provider_record))


def test_analysis_reports_each_pair_and_catches_a_mismatch_and_a_provider_reading_data(tmp_path: Path) -> None:
    for slot in links.slots():
        for owner, provider in slot:
            bad = (owner, provider) == ("inst-4", "inst-1")
            write_pair(tmp_path, owner, provider, same=not bad, provider_data=(owner, provider) == ("inst-2", "inst-3"))
    for site in HOSPITALS:
        (tmp_path / site / f"{site}.publication.json").write_text(json.dumps({"refused": True, "reason": "needs at least 3"}))
    summary = links.analyze(tmp_path)
    by_pair = {(p["owner"], p["provider"]): p for p in summary["pairs"]}
    assert len(by_pair) == 12
    assert by_pair[("inst-1", "inst-2")]["passed"] is True
    assert by_pair[("inst-1", "inst-2")]["forward_ms"]["network_p50"] == 100.0
    assert round(by_pair[("inst-1", "inst-2")]["goodput_mbit_s"], 2) == round(8 * 60 * 6_422_882 / 12.0 / 1e6, 2)
    assert by_pair[("inst-4", "inst-1")]["passed"] is False
    assert by_pair[("inst-2", "inst-3")]["isolation"]["isolated"] is False
    assert summary["all_passed"] is False and summary["all_isolated"] is False and summary["all_refused"] is True


def test_a_missing_pair_is_reported_not_skipped(tmp_path: Path) -> None:
    write_pair(tmp_path, "inst-1", "inst-2")
    summary = links.analyze(tmp_path)
    assert sum(1 for p in summary["pairs"] if p.get("missing")) == 11
    assert summary["all_passed"] is False
