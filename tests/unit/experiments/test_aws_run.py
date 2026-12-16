import json

import numpy as np

from experiments.distributed.aws_run import ops

NODES = {
    site: {"region": region, "instance_id": f"i-{index}", "private_ip": f"10.{index}0.1.5", "private_bucket": f"pv-{site}" if index < 5 else None,
           "shared_bucket": f"sh-{site}" if index < 5 else None}
    for index, (site, region) in enumerate([("inst-1", "ap-south-1"), ("inst-2", "ap-southeast-1"), ("inst-3", "ap-northeast-1"),
                                            ("inst-4", "ap-southeast-2"), ("witness-w", "ap-northeast-2")], start=1)
}  # fmt: skip


def test_each_run_dials_the_agents_on_private_addresses_with_one_epoch_per_round():
    parity, train = ops.deployment_for("g3-parity", NODES), ops.deployment_for("g3-train", NODES)
    assert parity.agents == {"inst-1": "10.10.1.5:7400", "inst-2": "10.20.1.5:7400", "inst-3": "10.30.1.5:7400", "inst-4": "10.40.1.5:7400"}
    assert (parity.rounds, train.rounds, parity.budget, parity.batch_size, parity.leader) == (1, 5, 351, 64, "inst-3")
    assert parity.namespace != train.namespace and parity.digest != train.digest
    assert parity.deadline > 351 * 2  # the window must outlast a full WAN epoch at about one batch per second


def test_a_host_serves_its_own_regional_bucket_and_talks_to_its_own_voter():
    host = ops.host_for("g3-train", "inst-2", NODES)
    assert (host.region_bucket, host.aws_region, host.advertise) == ("sh-inst-2", "ap-southeast-1", "10.20.1.5")
    assert host.etcd_endpoint == "10.20.1.5:2379" and host.root == "/opt/medweave/runs/g3-train"


def test_the_evaluation_file_holds_no_training_image(tmp_path):
    official = tmp_path / "official.npz"
    splits = {f"{split}_{part}": np.zeros((2, 28, 28, 3) if part == "images" else (2,), np.uint8)
              for split in ("train", "val", "test") for part in ("images", "labels")}  # fmt: skip
    np.savez(official, **splits)
    with np.load(ops.evaluation_file(official, tmp_path / "eval")) as written:
        assert sorted(written.files) == ["test_images", "test_labels", "val_images", "val_labels"]


def test_the_wan_matrix_covers_six_hospital_links_and_four_witness_links_from_both_ends():
    measured = {site: ops.wan_script(site, NODES).count("ping ") for site in NODES}
    assert measured == {"inst-1": 4, "inst-2": 4, "inst-3": 4, "inst-4": 4, "witness-w": 4}
    assert sum(measured.values()) == 2 * (6 + 4)


def test_ping_summaries_become_a_matrix_per_measuring_host(tmp_path):
    from experiments.distributed.aws_run import analyze

    output = "== inst-2 10.20.1.5\n50 packets transmitted, 50 received, 0% packet loss, time 9800ms\nrtt min/avg/max/mdev = 61.2/61.9/63.0/0.4 ms\n"
    (tmp_path / "wan.json").write_text(json.dumps({"inst-1": output}))
    assert analyze.wan(tmp_path / "wan.json") == {"inst-1": {"inst-2": {"loss_pct": 0.0, "min_ms": 61.2, "avg_ms": 61.9, "max_ms": 63.0, "mdev_ms": 0.4}}}


def test_owner_intervals_come_from_each_hosts_own_trace_and_prove_overlap(tmp_path):
    from experiments.distributed.aws_run import analyze

    calibration = {}
    for index, site in enumerate(analyze.HOSPITALS):
        offset = 100.0 * index  # each host clock far from the leader's
        events = [{"site": site, "owner": site, "contribution": f"run/r1-{site}/1", "point": "batches-started", "value": offset + 10},
                  {"site": site, "owner": site, "contribution": f"run/r1-{site}/1", "point": "batches-finished", "value": offset + 70}]  # fmt: skip
        (tmp_path / site).mkdir()
        (tmp_path / site / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events))
        calibration[site] = offset
    rounds = [{site: {"at": at, "offset": offset, "bound": 0.05} for site, offset in calibration.items()} for at in (0.0, 100.0)]
    (tmp_path / analyze.LEADER / "calibration.jsonl").write_text("\n".join(json.dumps(r) for r in rounds))
    result = analyze.overlap(tmp_path, 1)
    assert result["overlap_proven"] and 59.0 < result["lower_bound_s"] < 60.0
    assert {owner["seconds"] for owner in result["owners"].values()} == {60.0}
