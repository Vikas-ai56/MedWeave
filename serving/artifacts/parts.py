"""Load a release's Backbone, Head or Tail with the specs the release fixes for that part.

Head: the card's inputs → the contract's inputs. Backbone: the contract's inputs → its outputs.
Tail: the contract's outputs → the card's outputs.
"""

from serving.artifacts.onnx_model import OnnxModel
from serving.contract import BackboneCard, CutContract, HeadCard, TailCard


def load_backbone(card: BackboneCard, contract: CutContract, data: bytes) -> OnnxModel:
    return OnnxModel.load(data, card.onnx_sha256, contract.inputs, contract.outputs)


def load_head(card: HeadCard, contract: CutContract, data: bytes) -> OnnxModel:
    return OnnxModel.load(data, card.onnx_sha256, card.inputs, contract.inputs)


def load_tail(card: TailCard, contract: CutContract, data: bytes) -> OnnxModel:
    return OnnxModel.load(data, card.onnx_sha256, contract.outputs, card.outputs)
