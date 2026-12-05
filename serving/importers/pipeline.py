"""The two import steps, the same for every model; what is model-specific comes from the adapter.

`import_backbone` (MedWeave) writes `backbone.onnx`, `backbone.json` and `contract.json` into the release
folder. `import_plugs` (each hospital, on its own files) writes every Head and Tail of one site under
`plugs/<site>/heads/` and `plugs/<site>/tails/` as `<name>.onnx` plus a `<name>.json` card, then checks
parity for every Head–Tail pair and writes `plugs/<site>/parity.json`. It needs the Backbone checkpoint
for the torch chain. Design: docs/inference/02-artifacts-and-importer.md.
"""

import hashlib
from pathlib import Path

from pydantic import BaseModel

from serving.artifacts import load_backbone, load_head, load_tail
from serving.contract import (
    BackboneCard,
    CutContract,
    HeadCard,
    ParityReport,
    TailCard,
    contract_id,
)
from serving.importers.adapter import Adapter
from serving.importers.export import export_onnx
from serving.importers.parity import Part, check_chain


def import_backbone(adapter: Adapter, model_name: str, checkpoint: Path, release: Path) -> BackboneCard:
    contract = adapter.contract
    data = export_onnx(adapter.load_backbone(checkpoint), contract.inputs, contract.outputs)
    card = BackboneCard(
        model_name=model_name, contract_id=contract_id(contract), onnx_sha256=hashlib.sha256(data).hexdigest()
    )
    release.mkdir(parents=True, exist_ok=True)
    (release / "backbone.onnx").write_bytes(data)
    write_json(release / "backbone.json", card)
    write_json(release / "contract.json", contract)
    return card


def import_plugs(
    adapter: Adapter, site_id: str, checkpoint: Path, backbone_checkpoint: Path, data: Path, release: Path
) -> ParityReport:
    contract = CutContract.model_validate_json((release / "contract.json").read_text())
    backbone_card = BackboneCard.model_validate_json((release / "backbone.json").read_text())
    backbone_model = load_backbone(backbone_card, contract, (release / "backbone.onnx").read_bytes())
    backbone = Part(name="backbone", module=adapter.load_backbone(backbone_checkpoint), onnx_model=backbone_model)
    shared = {"site_id": site_id, "backbone_sha256": backbone_card.onnx_sha256, "contract_id": backbone_card.contract_id}
    site = release / "plugs" / site_id
    heads: dict[str, Part] = {}
    head_cards: dict[str, HeadCard] = {}
    for head in adapter.load_heads(checkpoint):
        onnx_bytes = export_onnx(head.module, head.inputs, contract.inputs)
        card = HeadCard(name=head.name, inputs=head.inputs, onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(), **shared)
        write_part(site / "heads", head.name, onnx_bytes, card)
        heads[head.name] = Part(name=head.name, module=head.module, onnx_model=load_head(card, contract, onnx_bytes))
        head_cards[head.name] = card
    tails: dict[str, Part] = {}
    tail_cards: dict[str, TailCard] = {}
    for tail in adapter.load_tails(checkpoint):
        onnx_bytes = export_onnx(tail.module, contract.outputs, tail.outputs)
        card = TailCard(
            name=tail.name,
            outputs=tail.outputs,
            labels=tail.labels,
            onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(),
            **shared,
        )
        write_part(site / "tails", tail.name, onnx_bytes, card)
        tails[tail.name] = Part(name=tail.name, module=tail.module, onnx_model=load_tail(card, contract, onnx_bytes))
        tail_cards[tail.name] = card
    checks = tuple(
        check_chain(head, backbone, tail, tail_cards[tail.name].labels, adapter.samples(head.name, data))
        for head in heads.values()
        for tail in tails.values()
    )
    report = ParityReport(
        site_id=site_id,
        backbone_sha256=backbone_card.onnx_sha256,
        head_sha256s={name: card.onnx_sha256 for name, card in head_cards.items()},
        tail_sha256s={name: card.onnx_sha256 for name, card in tail_cards.items()},
        checks=checks,
    )
    write_json(site / "parity.json", report)
    return report


def write_part(folder: Path, name: str, onnx_bytes: bytes, card: BaseModel) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.onnx").write_bytes(onnx_bytes)
    write_json(folder / f"{name}.json", card)


def write_json(path: Path, value: BaseModel) -> None:
    path.write_text(value.model_dump_json(indent=2) + "\n")
