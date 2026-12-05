"""Region backends: create-if-absent, concurrent creators, S3 request semantics, and location identity."""

import threading

import pytest
from artifact_helpers import AWS_REGION
from fake_s3 import FakeClientError

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.s3 import S3RegionStore


def test_create_if_absent_never_overwrites(make_region):
    region = make_region("hospital-a")
    assert region.put_if_absent("runs/r/objects/x", b"first") is True
    assert region.put_if_absent("runs/r/objects/x", b"second") is False
    assert region.get("runs/r/objects/x") == b"first" and region.get("runs/r/objects/missing") is None
    assert [info.key for info in region.list("runs/r/")] == ["runs/r/objects/x"]
    region.delete("runs/r/objects/x")
    region.delete("runs/r/objects/x")  # deleting again is a no-op
    assert region.get("runs/r/objects/x") is None


def test_concurrent_creators_of_one_key_produce_exactly_one_creation(make_region):
    region, start, created = make_region("hospital-a"), threading.Barrier(8), []

    def create():
        start.wait()
        created.append(region.put_if_absent("runs/r/objects/same", b"identical bytes"))

    threads = [threading.Thread(target=create) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sorted(created) == [False] * 7 + [True] and region.get("runs/r/objects/same") == b"identical bytes"


def test_location_comes_from_the_destination_itself(tmp_path, fake_s3):
    local = LocalRegionStore(tmp_path / "a" / ".." / "a", "hospital-a")
    assert local.location() == (tmp_path / "a").resolve().as_uri()  # resolved, so two spellings are one place
    fake_s3.create_bucket("medweave-hospital-a", AWS_REGION["hospital-a"])
    fake_s3.create_bucket("medweave-east", "us-east-1")
    assert S3RegionStore(fake_s3, "medweave-hospital-a", "hospital-a", FakeClientError).location() == "s3://medweave-hospital-a@ap-south-1"
    assert S3RegionStore(fake_s3, "medweave-east", "hospital-b", FakeClientError).location() == "s3://medweave-east@us-east-1"


def test_local_keys_cannot_escape_the_region_root(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        LocalRegionStore(tmp_path / "a", "hospital-a").put_if_absent("../outside", b"x")


def test_s3_puts_are_conditional_and_checksummed(fake_s3):
    fake_s3.create_bucket("b", "ap-south-1")
    region = S3RegionStore(fake_s3, "b", "hospital-a", FakeClientError, sleep=lambda _: None)
    assert region.put_if_absent("k", b"data") and not region.put_if_absent("k", b"other")
    puts = [r for r in fake_s3.requests if r[0] == "PutObject"]
    assert len(puts) == 2 and fake_s3.objects["b", "k"][0] == b"data"
    with pytest.raises(FakeClientError, match="BadDigest"):  # S3 refuses bytes that do not match the checksum
        fake_s3.put_object(Bucket="b", Key="k2", Body=b"data", IfNoneMatch="*", ChecksumSHA256="AAAA")


def test_s3_retries_a_conditional_conflict_and_surfaces_outages(fake_s3):
    fake_s3.create_bucket("b", "ap-south-1")
    region = S3RegionStore(fake_s3, "b", "hospital-a", FakeClientError, sleep=lambda _: None)
    fake_s3.conflicts = 2
    assert region.put_if_absent("k", b"data") is True  # two 409s, then created
    assert [r[0] for r in fake_s3.requests].count("PutObject") == 3
    fake_s3.down.add("b")
    with pytest.raises(FakeClientError, match="ServiceUnavailable"):
        region.put_if_absent("k3", b"data")


def test_s3_listing_follows_pagination():
    from fake_s3 import FakeS3

    s3 = FakeS3(page_size=2)
    s3.create_bucket("b", "ap-south-1")
    region = S3RegionStore(s3, "b", "hospital-a", FakeClientError)
    for i in range(5):
        region.put_if_absent(f"runs/r/objects/{i}", b"x")
    assert [info.key for info in region.list("runs/r/")] == [f"runs/r/objects/{i}" for i in range(5)]
    assert [r[0] for r in s3.requests].count("ListObjectsV2") == 3
