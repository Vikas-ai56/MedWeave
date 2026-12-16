import json
from pathlib import Path

from serving.artifacts.regional import RegionalArtifactStore

AWS_DEPLOY = Path(__file__).parents[3] / "serving" / "deploy" / "aws"


def test_existing_training_hospital_nodes_are_inference_peers_but_witness_is_excluded():
    inventory = json.loads((AWS_DEPLOY / "regional-nodes.json").read_text())
    nodes = inventory["nodes"]

    assert set(nodes) == {"ap-south-1", "ap-southeast-1", "ap-northeast-1", "ap-southeast-2"}
    assert {node["site_id"] for node in nodes.values()} == {"inst-1", "inst-2", "inst-3", "inst-4"}
    assert inventory["witness"]["inference_enabled"] is False
    for region, node in nodes.items():
        peers = {peer["node_name"] for peer_region, peer in nodes.items() if peer_region != region}
        assert len(peers) == 3
        assert node["shared_bucket"].endswith("-shared")
        assert node["private_bucket"].endswith("-private")


def test_existing_bucket_layout_maps_each_region_and_hospital_without_new_store():
    store = RegionalArtifactStore.from_layout_file(AWS_DEPLOY / "regional-artifacts.json", client_factory=lambda _: None)

    assert store.shared_buckets["ap-south-1"].name == "medweave-mumbai-bucket-shared"
    assert store.site_buckets["inst-1"].name == "medweave-mumbai-bucket-private"
    assert store.shared_buckets["ap-southeast-2"].name == "medweave-sydney-bucket-shared"
    assert store.site_buckets["inst-4"].name == "medweave-sydney-bucket-private"
