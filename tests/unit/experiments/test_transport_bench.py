"""T3.7 benchmark harness on the tiny shared data: parity first, then the counters it reports."""

import math

import pytest

from coordinator.engine.turn import MODEL_CONFIG
from experiments.distributed.transport_bench import Config, percentile, run_benchmark


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), "--site", "inst-1", "--site", "inst-2")


@pytest.fixture
def result(provisioned_data_dir, certs):
    config = Config(provisioned_data_dir, certs, batches=4, batch_size=4, runs=2, warmup=1, threads=2)
    return run_benchmark(config)


def test_both_paths_train_to_the_same_state_before_any_timing_is_used(result):
    assert result["parity"]["identical"] and result["parity"]["mismatches"] == []
    assert result["failures"] == [] and result["retries"] == {"relay": 0, "grpc": 0}
    assert result["torch_threads_seen"] == [2]  # owner and provider, both paths
    assert [(run["path"], run["run"], run["position"]) for run in result["raw"]] == [
        ("relay", 0, 0), ("grpc", 0, 1), ("grpc", 1, 0), ("relay", 1, 1),
    ]  # fmt: skip


def test_latency_is_reported_per_path_and_step_with_warmup_apart(result):
    for path in ("relay", "grpc"):
        for step in ("forward", "backward"):
            entry = result["latency"][f"{path}_{step}"]
            assert (entry["samples"], entry["runs"], len(entry["warmup_ms"])) == (2 * 3, 2, 2)
            assert 0 < entry["run_p50_ms"]["min"] <= entry["p50_ms"] <= entry["p95_ms"]
    for run in result["raw"]:
        assert len(run["forward_ms"]) == len(run["backward_ms"]) == 4 and run["setup_seconds"] > 0


def test_bytes_are_counted_per_leg_and_per_message(result):
    sample = 4 * (math.prod(MODEL_CONFIG.head_output_shape) + math.prod(MODEL_CONFIG.backbone_output_shape))
    assert result["bytes"]["raw_tensor_per_batch"] == {"owner_to_provider": 4 * sample, "provider_to_owner": 4 * sample}

    relay = result["bytes"]["relay"]
    assert relay["payload_legs_per_batch"] == 8 and relay["tls_connections_per_batch"] == 8
    assert all(value > 4 * sample / 2 for value in relay["http_bytes_per_batch"].values())  # one tensor plus headers per leg
    assert {"POST done 204", "GET done 200"} <= set(relay["other_exchanges_whole_turn"]["kinds"])

    grpc = result["bytes"]["grpc"]
    for side in ("owner_to_provider", "provider_to_owner"):
        assert grpc[side]["messages"] == 2 and grpc[side]["tensor_bytes"] == 4 * sample
        assert 0 < grpc[side]["message_bytes"] - grpc[side]["tensor_bytes"] < 2 * 200  # identity, shape, digest


def test_nearest_rank_percentile():
    values = [float(v) for v in range(1, 101)]
    assert (percentile(values, 0.5), percentile(values, 0.95), percentile([3.0], 0.95)) == (50.0, 95.0, 3.0)
