"""Cut contract rules, plugs of any input and output kind, Tail labels, and the release manifest's JSON form."""

import pytest

from serving.contract import (
    CutContract,
    DType,
    FileFormat,
    HeadCard,
    ReleaseManifest,
    TailCard,
    TensorSpec,
    ValidationError,
)

HEAD_OUTPUT = TensorSpec(name="head_output", dtype=DType.FLOAT32, shape=(1, 32, 14, 14))
BACKBONE_OUTPUT = TensorSpec(name="backbone_output", dtype=DType.FLOAT32, shape=(1, 128, 7, 7))
IMAGE = TensorSpec(name="image", dtype=DType.UINT8, shape=(1, 28, 28, 3))
PROBABILITIES = TensorSpec(name="probabilities", dtype=DType.FLOAT32, shape=(1, 3))
SHARED = {
    "site_id": "inst-1",
    "backbone_sha256": "b" * 64,
    "contract_id": "c" * 64,
    "file_format": FileFormat.TORCH_EXPORT,
    "file_sha256": "d" * 64,
}


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [((), (BACKBONE_OUTPUT,)), ((IMAGE,), (BACKBONE_OUTPUT,)), ((HEAD_OUTPUT, HEAD_OUTPUT), (BACKBONE_OUTPUT,))],
    ids=["no-inputs", "uint8-cut-tensor", "duplicate-names"],
)
def test_a_cut_contract_needs_unique_float32_tensors_on_each_side(inputs, outputs):
    with pytest.raises(ValidationError):
        CutContract(inputs=inputs, outputs=outputs)


def test_plugs_are_not_limited_to_one_image_in_and_class_probabilities_out():
    head = HeadCard(
        name="report-text",
        inputs=(
            TensorSpec(name="token_ids", dtype=DType.INT64, shape=(1, 256)),
            TensorSpec(name="attention_mask", dtype=DType.INT64, shape=(1, 256)),
        ),
        **SHARED,
    )
    tail = TailCard(
        name="similar-cases",
        outputs=(TensorSpec(name="embedding", dtype=DType.FLOAT32, shape=(1, 128)),),
        **SHARED,
    )
    assert HeadCard.model_validate_json(head.model_dump_json()) == head
    assert TailCard.model_validate_json(tail.model_dump_json()) == tail
    assert tail.labels == {}


@pytest.mark.parametrize(
    "labels",
    [{"logits": ("a", "b", "c")}, {"probabilities": ("a", "b")}],
    ids=["unknown-output", "wrong-count"],
)
def test_tail_labels_must_name_every_value_of_an_existing_output(labels):
    with pytest.raises(ValidationError):
        TailCard(name="tissue-class", outputs=(PROBABILITIES,), labels=labels, **SHARED)


def test_a_release_manifest_survives_a_json_round_trip(release):
    assert ReleaseManifest.model_validate_json(release.model_dump_json()) == release
