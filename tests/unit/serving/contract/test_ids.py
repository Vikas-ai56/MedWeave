"""Content ids: equal content gives an equal id; a real change gives a new one."""

from serving.contract import CutContract, DType, TensorSpec, contract_id, release_id
from serving.contract.ids import content_id


def test_key_order_does_not_change_an_id():
    assert content_id({"a": 1, "b": 2}) == content_id({"b": 2, "a": 1})


def test_a_contract_id_changes_when_a_tensor_or_the_order_changes(contract):
    reshaped = TensorSpec(name="head_output", dtype=DType.FLOAT32, shape=(1, 32, 7, 28))
    extra = TensorSpec(name="clinical", dtype=DType.FLOAT32, shape=(1, 4))
    ids = {
        contract_id(contract),
        contract_id(CutContract(inputs=(reshaped,), outputs=contract.outputs)),
        contract_id(CutContract(inputs=(contract.inputs[0], extra), outputs=contract.outputs)),
        contract_id(CutContract(inputs=(extra, contract.inputs[0]), outputs=contract.outputs)),
    }
    assert len(ids) == 4


def test_a_release_id_covers_the_cards_but_not_the_time(release):
    same = release_id(release.model, release.contract, release.backbone, release.heads, release.tails)
    retrained_tail = release.tails[0].model_copy(update={"onnx_sha256": "another"})
    changed = release_id(release.model, release.contract, release.backbone, release.heads, (retrained_tail, *release.tails[1:]))
    assert same == release.release_id
    assert changed != release.release_id
