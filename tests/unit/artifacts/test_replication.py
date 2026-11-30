"""Replication into three hospital regions, run against local directories and the offline S3 double."""

import threading

import pytest
from artifact_helpers import ELIGIBLE, Outage

from coordinator.artifacts.store import ArtifactError, ArtifactStore, NotDurable, sha256
from coordinator.control.records import ArtifactManifest

RUN = "run-c"
DATA = b"backbone v1 bytes"


def store(destinations) -> ArtifactStore:
    return ArtifactStore(RUN, destinations, ELIGIBLE)


def test_evidence_names_three_verified_regions_and_the_content_digest(regions):
    replication = store(regions[:3]).replicate("backbone", DATA)
    assert replication.durable and [c.object for c in replication.copies] == ["created"] * 3
    evidence = replication.evidence()
    assert evidence == ArtifactManifest(sha256(DATA), f"runs/{RUN}/manifests/sha256/{sha256(DATA)}.json", ELIGIBLE[:3])
    for region in regions[:3]:
        assert region.get(f"runs/{RUN}/objects/sha256/{sha256(DATA)}") == DATA


def test_a_retry_verifies_the_existing_copies_instead_of_rewriting_them(regions):
    first = store(regions[:3]).replicate("contribution", DATA)
    again = store(regions[:3]).replicate("contribution", DATA)
    assert [(c.object, c.manifest, c.verified) for c in again.copies] == [("existing", "existing", True)] * 3
    assert again.evidence() == first.evidence()


def test_corrupt_bytes_at_an_existing_digest_key_are_not_counted(regions):
    digest = sha256(DATA)
    regions[1].store.put_if_absent(f"runs/{RUN}/objects/sha256/{digest}", b"not the content")
    three = store(regions[:3]).replicate("backbone", DATA)
    assert not three.durable and three.verified_regions == ("hospital-a", "hospital-c")
    assert three.copies[1].error == "stored bytes do not match the digest" and three.copies[1].object == "existing"
    with pytest.raises(NotDurable, match="hospital-b"):
        three.evidence()
    assert regions[1].get(f"runs/{RUN}/objects/sha256/{digest}") == b"not the content"  # never overwritten

    four = store(regions).replicate("backbone", DATA)  # a fourth hospital can still give three verified copies
    assert four.evidence().regions == ("hospital-a", "hospital-c", "hospital-d")


def test_a_manifest_that_differs_is_not_counted(regions):
    digest = sha256(DATA)
    regions[0].store.put_if_absent(f"runs/{RUN}/manifests/sha256/{digest}.json", b'{"kind":"other"}')
    replication = store(regions[:3]).replicate("backbone", DATA)
    assert replication.copies[0].error == "stored manifest differs" and not replication.durable


def test_concurrent_creators_of_identical_content_both_get_evidence_and_one_copy_per_region(regions):
    start, results = threading.Barrier(2), []

    def replicate():
        start.wait()
        results.append(store(regions[:3]).replicate("contribution", DATA))

    threads = [threading.Thread(target=replicate) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert len(results) == 2 and results[0].evidence() == results[1].evidence()
    for i in range(3):  # each region's object was created by exactly one of the two
        assert sorted(r.copies[i].object for r in results) == ["created", "existing"]
        assert [info.key for info in regions[i].list(f"runs/{RUN}/objects/")] == [f"runs/{RUN}/objects/sha256/{sha256(DATA)}"]


def test_one_region_cannot_count_twice(make_region):
    a, b = make_region("hospital-a"), make_region("hospital-b")
    with pytest.raises(ArtifactError, match="configured twice"):  # two destinations labelled with one region
        store([a, make_region("hospital-a", physical="hospital-c"), b])
    with pytest.raises(ArtifactError, match="share one physical location"):  # two labels, one place
        store([a, b, make_region("hospital-c", physical="hospital-a")])


def test_the_witness_and_private_checkpoints_never_enter_artifact_storage(regions, make_region):
    with pytest.raises(ArtifactError, match="eligible hospital regions"):
        store([*regions[:2], make_region("witness-w")])
    with pytest.raises(ArtifactError, match="at least 3"):
        store(regions[:2])
    for private in ("head", "tail", "optimizer", "institution-checkpoint"):
        with pytest.raises(ArtifactError, match="private checkpoints stay at their home hospital"):
            store(regions[:3]).replicate(private, DATA)
    assert all(region.list(f"runs/{RUN}/") == [] for region in regions)  # nothing was written anywhere


def test_an_unreachable_region_is_an_outcome_and_verify_reports_each_copy(regions):
    regions[2].down = True
    partial = store(regions[:3]).replicate("backbone", DATA)
    assert partial.verified_regions == ("hospital-a", "hospital-b") and "unreachable" in partial.copies[2].error
    regions[2].down = False
    check = store(regions[:3]).verify(sha256(DATA))
    assert [c.verified for c in check.copies] == [True, True, False] and check.copies[2].error == "manifest missing"
    assert check.kind == "backbone" and isinstance(regions[2], Outage)


def test_read_returns_the_first_copy_that_hashes_to_the_digest(regions):
    digest = sha256(DATA)
    regions[0].store.put_if_absent(f"runs/{RUN}/objects/sha256/{digest}", b"not the content")
    regions[1].down = True
    artifacts = store(regions[:3])
    artifacts.replicate("backbone", DATA)
    assert artifacts.read(digest) == DATA  # a's copy is corrupt, b is unreachable: c's copy is read
    regions[2].down = True
    with pytest.raises(ArtifactError, match="no verified copy") as refused:
        artifacts.read(digest)
    assert "stored bytes do not match the digest" in str(refused.value) and "unreachable" in str(refused.value)
