"""Region destinations for both backends, an outage switch, and the control backends to publish through.

Local regions are temporary directories; S3 regions are buckets on the offline `FakeS3`, placed in the
plan's AWS regions. Neither touches AWS. The etcd control backend is the C2 five-voter cluster
(`tests/unit/conftest.py`) and needs MEDWEAVE_ETCD_BIN.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "control"))  # the control contract's run fixtures

from artifact_helpers import AWS_REGION, ELIGIBLE, Outage
from fake_s3 import FakeClientError, FakeS3

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.s3 import S3RegionStore
from coordinator.control.memory import MemoryCluster


@pytest.fixture
def fake_s3() -> FakeS3:
    return FakeS3()


@pytest.fixture(params=["local", "s3"])
def region_backend(request) -> str:
    return request.param


@pytest.fixture
def make_region(region_backend, tmp_path, fake_s3):
    """`make(hospital, physical=None)`: a destination labelled `hospital`, stored at `physical`'s place."""

    def make(hospital: str, physical: str | None = None):
        physical = physical or hospital
        if region_backend == "local":
            return LocalRegionStore(tmp_path / "regions" / physical, hospital)
        bucket = f"medweave-{physical}"
        if bucket not in fake_s3.buckets:
            fake_s3.create_bucket(bucket, AWS_REGION[physical])
        return S3RegionStore(fake_s3, bucket, hospital, FakeClientError, sleep=lambda _: None)

    return make


@pytest.fixture
def regions(make_region):
    """Four hospital destinations, each behind an outage switch."""
    return [Outage(make_region(hospital)) for hospital in ELIGIBLE]


@pytest.fixture(params=["memory", pytest.param("etcd", marks=pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN"))])
def control_backend(request):
    if request.param == "memory":
        return MemoryCluster(frozenset(ELIGIBLE))
    return request.getfixturevalue("etcd_backend")
