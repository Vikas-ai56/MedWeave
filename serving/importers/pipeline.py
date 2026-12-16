"""The two import steps, the same for every model and file format: what is model-specific comes from the
adapter, what is format-specific from the exporter and the runner.

`import_backbone` (MedWeave, on the machine that will serve the Backbone) exports the Backbone, checks it
against PyTorch on fixed random cut tensors (and, when it is made to run several requests at once, checks
a full batch row by row against one-at-a-time PyTorch answers), and writes `backbone<suffix>`, `backbone.json`,
`contract.json` and `backbone-parity.json` into the release folder. `import_plugs` (each hospital, on its
own files) refuses any Backbone checkpoint other than the one the Backbone card records, writes every Head
and Tail of one site under `plugs/<site>/heads/` and `plugs/<site>/tails/` as `<name><suffix>` plus a
`<name>.json` card, checks every Head–Tail pair with the PyTorch Backbone in both chains and against the
true labels of the adapter's samples, and writes `plugs/<site>/parity.json`; a pair whose served accuracy is
more than `ACCURACY_TOLERANCE` below `training_accuracy` (the test accuracy the training run recorded for the
site) fails. Files are written even when parity fails; `assemble` refuses them. Design:
docs/inference/02-artifacts-and-importer.md.
"""

import hashlib
from pathlib import Path

from pydantic import BaseModel

from serving.artifacts import load_backbone, load_head, load_tail
from serving.artifacts.torch_runner import TorchRunner
from serving.contract import (
    BackboneCard,
    BackboneParityReport,
    CutContract,
    FileFormat,
    HeadCard,
    PairCheck,
    PlugParityReport,
    TailCard,
    contract_id,
    part_file_name,
)
from serving.importers.adapter import Adapter, ImporterError, TorchHead, TorchTail
from serving.importers.exporters import export_part
from serving.importers.parity import Stage, batch_differences, compare, cut_samples


def import_backbone(
    adapter: Adapter,
    *,
    file_format: FileFormat,
    model_name: str,
    checkpoint: Path,
    release: Path,
    max_batch: int = 1,
) -> BackboneParityReport:
    contract = adapter.contract
    module = adapter.load_backbone(checkpoint)
    data = export_part(file_format, module, contract.inputs, contract.outputs, max_batch)
    card = BackboneCard(
        model_name=model_name,
        contract_id=contract_id(contract),
        file_format=file_format,
        file_sha256=bytes_sha256(data),
        checkpoint_sha256=file_sha256(checkpoint),
        max_batch=max_batch,
    )
    reference = TorchRunner(module, contract.inputs, contract.outputs)
    served = load_backbone(card, contract, data)
    stage = Stage(role="backbone", reference=reference, served=served)
    check = compare((stage,), (), cut_samples(contract.inputs))
    if max_batch > 1:
        check = check.model_copy(
            update={"max_abs_diff": {**check.max_abs_diff, **batch_differences(reference, served, contract.inputs, max_batch)}}
        )
    report = BackboneParityReport(backbone_sha256=card.file_sha256, check=check)
    release.mkdir(parents=True, exist_ok=True)
    (release / part_file_name("backbone", file_format)).write_bytes(data)
    write_json(release / "backbone.json", card)
    write_json(release / "contract.json", contract)
    write_json(release / "backbone-parity.json", report)
    return report


def import_plugs(
    adapter: Adapter,
    *,
    file_format: FileFormat,
    site_id: str,
    checkpoint: Path,
    backbone_checkpoint: Path,
    data: Path,
    release: Path,
    training_accuracy: float,
) -> PlugParityReport:
    contract = CutContract.model_validate_json((release / "contract.json").read_text())
    backbone_card = BackboneCard.model_validate_json((release / "backbone.json").read_text())
    if file_sha256(backbone_checkpoint) != backbone_card.checkpoint_sha256:
        raise ImporterError(f"{backbone_checkpoint} is not the checkpoint this release's Backbone was made from")
    backbone = TorchRunner(adapter.load_backbone(backbone_checkpoint), contract.inputs, contract.outputs)
    backbone_stage = Stage(role="backbone", reference=backbone, served=backbone)
    site = release / "plugs" / site_id
    heads = [
        import_head(head, file_format, site_id, backbone_card, contract, site / "heads")
        for head in adapter.load_heads(checkpoint)
    ]
    tails = [
        import_tail(tail, file_format, site_id, backbone_card, contract, site / "tails")
        for tail in adapter.load_tails(checkpoint)
    ]
    pairs = tuple(
        PairCheck(
            head_name=head_card.name,
            tail_name=tail_card.name,
            check=compare(
                (head_stage, backbone_stage, tail_stage),
                tail_card.labels,
                adapter.samples(head_card.name, data),
                adapter.sample_labels(head_card.name, data),
            ),
            training_accuracy=training_accuracy,
        )
        for head_card, head_stage in heads
        for tail_card, tail_stage in tails
    )
    report = PlugParityReport(
        site_id=site_id,
        backbone_sha256=backbone_card.file_sha256,
        head_sha256s={card.name: card.file_sha256 for card, _ in heads},
        tail_sha256s={card.name: card.file_sha256 for card, _ in tails},
        pairs=pairs,
    )
    write_json(site / "parity.json", report)
    return report


def import_head(
    head: TorchHead,
    file_format: FileFormat,
    site_id: str,
    backbone: BackboneCard,
    contract: CutContract,
    folder: Path,
) -> tuple[HeadCard, Stage]:
    data = export_part(file_format, head.module, head.inputs, contract.inputs)
    card = HeadCard(
        name=head.name,
        site_id=site_id,
        backbone_sha256=backbone.file_sha256,
        contract_id=backbone.contract_id,
        inputs=head.inputs,
        file_format=file_format,
        file_sha256=bytes_sha256(data),
    )
    write_part(folder, card.name, file_format, data, card)
    reference = TorchRunner(head.module, head.inputs, contract.inputs)
    return card, Stage(role="head", reference=reference, served=load_head(card, contract, data))


def import_tail(
    tail: TorchTail,
    file_format: FileFormat,
    site_id: str,
    backbone: BackboneCard,
    contract: CutContract,
    folder: Path,
) -> tuple[TailCard, Stage]:
    data = export_part(file_format, tail.module, contract.outputs, tail.outputs)
    card = TailCard(
        name=tail.name,
        site_id=site_id,
        backbone_sha256=backbone.file_sha256,
        contract_id=backbone.contract_id,
        outputs=tail.outputs,
        labels=tail.labels,
        file_format=file_format,
        file_sha256=bytes_sha256(data),
    )
    write_part(folder, card.name, file_format, data, card)
    reference = TorchRunner(tail.module, contract.outputs, tail.outputs)
    return card, Stage(role="tail", reference=reference, served=load_tail(card, contract, data))


def write_part(folder: Path, name: str, file_format: FileFormat, data: bytes, card: BaseModel) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / part_file_name(name, file_format)).write_bytes(data)
    write_json(folder / f"{name}.json", card)


def write_json(path: Path, value: BaseModel) -> None:
    path.write_text(value.model_dump_json(indent=2) + "\n")


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
