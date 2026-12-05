"""Build a release manifest from a release folder's JSON: the contract, the Backbone card and parity
report, and each site's Head and Tail cards and parity report. Part files do not need to be in the folder.

Refuses the release unless:
- the Backbone card names the folder's contract, and the Backbone has a passed parity report for its file;
- every Head and Tail card belongs to its site's folder and names the Backbone's SHA-256 and contract id;
- every site has at least one Head and one Tail, and no two Heads or two Tails at a site share a name;
- every site has a passed parity report that matches its cards and covers each Head–Tail pair.
Design: docs/inference/02-artifacts-and-importer.md.
"""

from datetime import datetime
from pathlib import Path

from serving.contract import (
    BackboneCard,
    BackboneParityReport,
    Criticality,
    CutContract,
    HeadCard,
    ModelCard,
    PlugParityReport,
    ReleaseManifest,
    TailCard,
    contract_id,
    release_id,
)


class ReleaseError(ValueError):
    pass


def assemble(release: Path, criticality: Criticality, created_at: datetime) -> ReleaseManifest:
    contract = CutContract.model_validate_json((release / "contract.json").read_text())
    backbone = BackboneCard.model_validate_json((release / "backbone.json").read_text())
    if backbone.contract_id != contract_id(contract):
        raise ReleaseError("backbone.json and contract.json name different contracts")
    check_backbone_parity(release, backbone)
    plugs = release / "plugs"
    sites = sorted(path for path in plugs.iterdir() if path.is_dir()) if plugs.is_dir() else []
    if not sites:
        raise ReleaseError(f"{plugs} has no site folders")
    heads: list[HeadCard] = []
    tails: list[TailCard] = []
    for site in sites:
        site_heads = [HeadCard.model_validate_json(path.read_text()) for path in sorted(site.glob("heads/*.json"))]
        site_tails = [TailCard.model_validate_json(path.read_text()) for path in sorted(site.glob("tails/*.json"))]
        check_cards(site.name, site_heads, site_tails, backbone)
        check_parity(site, site_heads, site_tails, backbone)
        heads += site_heads
        tails += site_tails
    model = ModelCard(model_name=backbone.model_name, criticality=criticality)
    return ReleaseManifest(
        release_id=release_id(model, contract, backbone, tuple(heads), tuple(tails)),
        model=model,
        contract=contract,
        backbone=backbone,
        heads=tuple(heads),
        tails=tuple(tails),
        created_at=created_at,
    )


def check_cards(site_id: str, heads: list[HeadCard], tails: list[TailCard], backbone: BackboneCard) -> None:
    if not heads or not tails:
        raise ReleaseError(f"site {site_id} needs at least one Head and one Tail")
    for role, cards in (("Head", heads), ("Tail", tails)):
        names = [card.name for card in cards]
        if len(set(names)) != len(names):
            raise ReleaseError(f"site {site_id} has two {role}s with the same name")
        for card in cards:
            if card.site_id != site_id:
                raise ReleaseError(f"{role} {card.name} in {site_id}'s folder belongs to site {card.site_id}")
            if card.backbone_sha256 != backbone.file_sha256 or card.contract_id != backbone.contract_id:
                raise ReleaseError(f"site {site_id} {role} {card.name} was made for another Backbone or contract")


def check_backbone_parity(release: Path, backbone: BackboneCard) -> None:
    path = release / "backbone-parity.json"
    if not path.is_file():
        raise ReleaseError("the Backbone has no parity report")
    report = BackboneParityReport.model_validate_json(path.read_text())
    if report.backbone_sha256 != backbone.file_sha256:
        raise ReleaseError("the Backbone's parity report is for another file")
    if not report.passed:
        raise ReleaseError("the Backbone failed the parity check")


def check_parity(site: Path, heads: list[HeadCard], tails: list[TailCard], backbone: BackboneCard) -> None:
    path = site / "parity.json"
    if not path.is_file():
        raise ReleaseError(f"site {site.name} has no parity report")
    report = PlugParityReport.model_validate_json(path.read_text())
    matches_cards = (
        report.site_id == site.name
        and report.backbone_sha256 == backbone.file_sha256
        and report.head_sha256s == {card.name: card.file_sha256 for card in heads}
        and report.tail_sha256s == {card.name: card.file_sha256 for card in tails}
        and {(pair.head_name, pair.tail_name) for pair in report.pairs}
        == {(head.name, tail.name) for head in heads for tail in tails}
    )
    if not matches_cards:
        raise ReleaseError(f"site {site.name}'s parity report does not match its cards")
    if not report.passed:
        raise ReleaseError(f"site {site.name} failed the parity check")
