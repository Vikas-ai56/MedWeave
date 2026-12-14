"""Load a release's Backbone, Head or Tail with the runtime its card names and the specs the release fixes.

Head: the card's inputs → the contract's inputs. Backbone: the contract's inputs → its outputs.
Tail: the contract's outputs → the card's outputs.
"""

from serving.artifacts.runner import Runner, load_runner
from serving.contract import BackboneCard, CutContract, HeadCard, TailCard


def load_backbone(card: BackboneCard, contract: CutContract, data: bytes) -> Runner:
    return load_runner(card.file_format, data, card.file_sha256, contract.inputs, contract.outputs, card.max_batch)


def load_head(card: HeadCard, contract: CutContract, data: bytes) -> Runner:
    return load_runner(card.file_format, data, card.file_sha256, card.inputs, contract.inputs)


def load_tail(card: TailCard, contract: CutContract, data: bytes) -> Runner:
    return load_runner(card.file_format, data, card.file_sha256, contract.outputs, card.outputs)
