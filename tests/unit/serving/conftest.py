"""PathCNN v1 serving objects for tests. Digests are made up; no model runs in these tests."""

import hashlib
from datetime import UTC, datetime

import pytest

from serving.contract import (
    BackboneCard,
    Criticality,
    CutContract,
    DType,
    FileFormat,
    HeadCard,
    ModelCard,
    ReleaseManifest,
    ServedModel,
    ServedRelease,
    ServingManifest,
    TailCard,
    TensorSpec,
    contract_id,
    release_id,
)

CLASS_NAMES = (
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth muscle",
    "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
)
SITE_IDS = ("inst-1", "inst-2")
CREATED_AT = datetime(2026, 12, 4, 9, 30, tzinfo=UTC)


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def contract() -> CutContract:
    return CutContract(
        inputs=(TensorSpec(name="head_output", dtype=DType.FLOAT32, shape=(1, 32, 14, 14)),),
        outputs=(TensorSpec(name="backbone_output", dtype=DType.FLOAT32, shape=(1, 128, 7, 7)),),
    )


@pytest.fixture
def release(contract: CutContract) -> ReleaseManifest:
    model = ModelCard(model_name="pathmnist", criticality=Criticality.ROUTINE)
    backbone = BackboneCard(
        model_name="pathmnist",
        contract_id=contract_id(contract),
        file_format=FileFormat.ONNX,
        file_sha256=sha256_of("backbone"),
        checkpoint_sha256=sha256_of("backbone checkpoint"),
    )
    shared = {"backbone_sha256": backbone.file_sha256, "contract_id": contract_id(contract), "file_format": FileFormat.ONNX}
    heads = tuple(
        HeadCard(
            name="tile",
            site_id=site_id,
            inputs=(TensorSpec(name="image", dtype=DType.UINT8, shape=(1, 28, 28, 3)),),
            file_sha256=sha256_of(f"{site_id}/head"),
            **shared,
        )
        for site_id in SITE_IDS
    )
    tails = tuple(
        TailCard(
            name="tissue-class",
            site_id=site_id,
            outputs=(TensorSpec(name="probabilities", dtype=DType.FLOAT32, shape=(1, len(CLASS_NAMES))),),
            labels={"probabilities": CLASS_NAMES},
            file_sha256=sha256_of(f"{site_id}/tail"),
            **shared,
        )
        for site_id in SITE_IDS
    )
    return ReleaseManifest(
        release_id=release_id(model, contract, backbone, heads, tails),
        model=model,
        contract=contract,
        backbone=backbone,
        heads=heads,
        tails=tails,
        created_at=CREATED_AT,
    )


@pytest.fixture
def served_release(release: ReleaseManifest) -> ServedRelease:
    return ServedRelease(
        release_id=release.release_id,
        contract=release.contract,
        site_ids=SITE_IDS,
        worker_url="https://medweave--pathmnist.modal.run",
    )


@pytest.fixture
def serving_manifest(served_release: ServedRelease) -> ServingManifest:
    model = ServedModel(model_name="pathmnist", criticality=Criticality.ROUTINE, latest=served_release)
    return ServingManifest(version=1, models=(model,))
