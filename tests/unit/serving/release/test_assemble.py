"""`assemble`: rebuilds a release from its JSON cards and refuses cards or parity reports that do not fit."""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel

from serving.contract import (
    BackboneCard,
    BackboneParityReport,
    CutContract,
    HeadCard,
    PairCheck,
    ParityCheck,
    PlugParityReport,
    ReleaseManifest,
    TailCard,
)
from serving.release import ReleaseError, assemble


def write(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json())


PASSING_CHECK = ParityCheck(
    samples=8,
    max_abs_diff={"tail/probabilities": 1e-5},
    label_agreement={"probabilities": 1.0},
    accuracy={"probabilities": 0.875},
)
TRAINING_ACCURACY = 0.88


def passing_report(site_id: str, heads: list[HeadCard], tails: list[TailCard], backbone_sha256: str) -> PlugParityReport:
    return PlugParityReport(
        site_id=site_id,
        backbone_sha256=backbone_sha256,
        head_sha256s={head.name: head.file_sha256 for head in heads},
        tail_sha256s={tail.name: tail.file_sha256 for tail in tails},
        pairs=tuple(
            PairCheck(head_name=head.name, tail_name=tail.name, check=PASSING_CHECK, training_accuracy=TRAINING_ACCURACY)
            for head in heads
            for tail in tails
        ),
    )


@pytest.fixture
def release_folder(tmp_path: Path, release: ReleaseManifest) -> Path:
    folder = tmp_path / "release"
    write(folder / "contract.json", release.contract)
    write(folder / "backbone.json", release.backbone)
    backbone_check = ParityCheck(samples=64, max_abs_diff={"backbone/backbone_output": 2e-5})
    write(folder / "backbone-parity.json", BackboneParityReport(backbone_sha256=release.backbone.file_sha256, check=backbone_check))
    for site_id in sorted({head.site_id for head in release.heads}):
        heads = [head for head in release.heads if head.site_id == site_id]
        tails = [tail for tail in release.tails if tail.site_id == site_id]
        for head in heads:
            write(folder / "plugs" / site_id / "heads" / f"{head.name}.json", head)
        for tail in tails:
            write(folder / "plugs" / site_id / "tails" / f"{tail.name}.json", tail)
        write(folder / "plugs" / site_id / "parity.json", passing_report(site_id, heads, tails, release.backbone.file_sha256))
    return folder


def rewrite(path: Path, card_type: type[BaseModel], **changes: object) -> None:
    write(path, card_type.model_validate_json(path.read_text()).model_copy(update=changes))


def other_contract(folder: Path) -> None:
    contract = CutContract.model_validate_json((folder / "contract.json").read_text())
    reshaped = contract.outputs[0].model_copy(update={"shape": (1, 64, 7, 7)})
    write(folder / "contract.json", contract.model_copy(update={"outputs": (reshaped,)}))


def head_for_another_backbone(folder: Path) -> None:
    rewrite(folder / "plugs/inst-1/heads/tile.json", HeadCard, backbone_sha256="0" * 64)


def refresh_parity(folder: Path, site_id: str) -> None:
    site = folder / "plugs" / site_id
    heads = [HeadCard.model_validate_json(path.read_text()) for path in sorted(site.glob("heads/*.json"))]
    tails = [TailCard.model_validate_json(path.read_text()) for path in sorted(site.glob("tails/*.json"))]
    backbone = BackboneCard.model_validate_json((folder / "backbone.json").read_text())
    write(site / "parity.json", passing_report(site_id, heads, tails, backbone.file_sha256))


def card_in_another_site(folder: Path) -> None:
    rewrite(folder / "plugs/inst-1/heads/tile.json", HeadCard, name="copied")
    shutil.move(folder / "plugs/inst-1/heads/tile.json", folder / "plugs/inst-2/heads/copied.json")
    shutil.copy(folder / "plugs/inst-2/heads/tile.json", folder / "plugs/inst-1/heads/tile.json")
    rewrite(folder / "plugs/inst-1/heads/tile.json", HeadCard, site_id="inst-1")
    refresh_parity(folder, "inst-1")
    refresh_parity(folder, "inst-2")


def site_without_a_tail(folder: Path) -> None:
    (folder / "plugs/inst-2/tails/tissue-class.json").unlink()


def two_heads_with_one_name(folder: Path) -> None:
    shutil.copy(folder / "plugs/inst-1/heads/tile.json", folder / "plugs/inst-1/heads/tile-again.json")


def missing_parity(folder: Path) -> None:
    (folder / "plugs/inst-1/parity.json").unlink()


def parity_for_other_files(folder: Path) -> None:
    rewrite(folder / "plugs/inst-1/parity.json", PlugParityReport, head_sha256s={"tile": "0" * 64})


def parity_with(folder: Path, **changes: object) -> None:
    path = folder / "plugs/inst-1/parity.json"
    report = PlugParityReport.model_validate_json(path.read_text())
    pair = report.pairs[0]
    write(path, report.model_copy(update={"pairs": (pair.model_copy(update={"check": pair.check.model_copy(update=changes)}),)}))


def values_too_far_apart(folder: Path) -> None:
    parity_with(folder, max_abs_diff={"tail/probabilities": 0.01})


def top_labels_disagree(folder: Path) -> None:
    parity_with(folder, label_agreement={"probabilities": 0.999})


def missing_backbone_parity(folder: Path) -> None:
    (folder / "backbone-parity.json").unlink()


def backbone_parity_for_another_file(folder: Path) -> None:
    rewrite(folder / "backbone-parity.json", BackboneParityReport, backbone_sha256="0" * 64)


def backbone_values_too_far_apart(folder: Path) -> None:
    path = folder / "backbone-parity.json"
    report = BackboneParityReport.model_validate_json(path.read_text())
    write(path, report.model_copy(update={"check": report.check.model_copy(update={"max_abs_diff": {"backbone/backbone_output": 0.01}})}))


def test_assemble_rebuilds_the_release_from_its_cards(release_folder, release):
    assert assemble(release_folder, release.model.criticality, release.created_at) == release


@pytest.mark.parametrize(
    "break_folder",
    [
        other_contract,
        missing_backbone_parity,
        backbone_parity_for_another_file,
        backbone_values_too_far_apart,
        head_for_another_backbone,
        card_in_another_site,
        site_without_a_tail,
        two_heads_with_one_name,
        missing_parity,
        parity_for_other_files,
        values_too_far_apart,
        top_labels_disagree,
    ],
)
def test_assemble_refuses_cards_and_reports_that_do_not_fit(
    release_folder: Path, release: ReleaseManifest, break_folder: Callable[[Path], None]
):
    break_folder(release_folder)
    with pytest.raises(ReleaseError):
        assemble(release_folder, release.model.criticality, release.created_at)
