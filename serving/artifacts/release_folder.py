"""Read a release folder: its manifest, and the part files a machine needs.

`read_release` refuses a manifest whose id is not the id its own cards give, so a hand-edited card is
caught before any file is used. A worker reads the Backbone; a PC reads one Head and one Tail of its own
site and checks that both were made for this release's Backbone and contract. Part files are checked
against their card's SHA-256 when loaded (`load_runner`). Design: docs/inference/02-artifacts-and-importer.md.
"""

from dataclasses import dataclass
from pathlib import Path

from serving.artifacts.parts import load_backbone, load_head, load_tail
from serving.artifacts.runner import ModelFileError, Runner
from serving.contract import (
    HeadCard,
    ReleaseManifest,
    TailCard,
    part_file_name,
    release_id,
)


@dataclass(frozen=True)
class Plugs:
    head: Runner
    head_card: HeadCard
    tail: Runner
    tail_card: TailCard


def read_release(folder: Path) -> ReleaseManifest:
    manifest = ReleaseManifest.model_validate_json((folder / "release.json").read_text())
    expected = release_id(manifest.model, manifest.contract, manifest.backbone, manifest.heads, manifest.tails)
    if manifest.release_id != expected:
        raise ModelFileError(f"{folder / 'release.json'} names release {manifest.release_id[:12]} but its cards give {expected[:12]}")
    return manifest


def read_backbone(folder: Path, manifest: ReleaseManifest) -> Runner:
    card = manifest.backbone
    data = (folder / part_file_name("backbone", card.file_format)).read_bytes()
    return load_backbone(card, manifest.contract, data)


def read_plugs(folder: Path, manifest: ReleaseManifest, site_id: str, head_name: str, tail_name: str) -> Plugs:
    head_card = find_card(manifest.heads, site_id, head_name, "Head")
    tail_card = find_card(manifest.tails, site_id, tail_name, "Tail")
    for card in (head_card, tail_card):
        if card.backbone_sha256 != manifest.backbone.file_sha256 or card.contract_id != manifest.backbone.contract_id:
            raise ModelFileError(f"{card.name} was made for another Backbone than release {manifest.release_id[:12]}")
    site = folder / "plugs" / site_id
    head_data = (site / "heads" / part_file_name(head_name, head_card.file_format)).read_bytes()
    tail_data = (site / "tails" / part_file_name(tail_name, tail_card.file_format)).read_bytes()
    return Plugs(
        head=load_head(head_card, manifest.contract, head_data),
        head_card=head_card,
        tail=load_tail(tail_card, manifest.contract, tail_data),
        tail_card=tail_card,
    )


def find_card[Card: (HeadCard, TailCard)](cards: tuple[Card, ...], site_id: str, name: str, role: str) -> Card:
    for card in cards:
        if card.site_id == site_id and card.name == name:
            return card
    raise ModelFileError(f"release has no {role} {name!r} for site {site_id!r}")
