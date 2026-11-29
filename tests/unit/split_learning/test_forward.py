import torch

from split_learning.backbone import build_backbone
from split_learning.config import SplitModelConfig
from split_learning.forward import backbone_forward, head_forward, tail_forward
from split_learning.head import build_head
from split_learning.path_cnn import path_cnn_v1_config
from split_learning.tail import build_tail


def test_head_forward_sends_detached_activations(config: SplitModelConfig, batch) -> None:
    inputs, _ = batch
    smashed, head_pass = head_forward(build_head(config), inputs)

    assert not smashed.requires_grad
    assert head_pass.activations.requires_grad
    assert smashed.shape == (inputs.shape[0], *config.head_output_shape)


def test_backbone_forward_returns_detached_output(config: SplitModelConfig, batch) -> None:
    inputs, _ = batch
    smashed, _ = head_forward(build_head(config), inputs)
    output, backbone_pass = backbone_forward(build_backbone(config), smashed)

    assert not output.requires_grad
    assert backbone_pass.received.requires_grad and backbone_pass.received.is_leaf
    assert output.shape == (inputs.shape[0], *config.backbone_output_shape)


def test_tail_forward_computes_loss_from_local_labels(config: SplitModelConfig, batch) -> None:
    inputs, labels = batch
    smashed, _ = head_forward(build_head(config), inputs)
    output, _ = backbone_forward(build_backbone(config), smashed)
    tail_pass = tail_forward(build_tail(config), output, labels)

    assert tail_pass.logits.shape == (inputs.shape[0], config.num_classes)
    assert tail_pass.loss.ndim == 0 and tail_pass.loss.item() > 0


def test_sent_tensors_do_not_share_memory_with_the_sender(config: SplitModelConfig, batch) -> None:
    inputs, _ = batch
    smashed, head_pass = head_forward(build_head(config), inputs)
    output, backbone_pass = backbone_forward(build_backbone(config), smashed)
    head_activations, backbone_output = head_pass.activations.clone(), backbone_pass.output.clone()

    smashed.add_(1.0)
    output.add_(1.0)

    assert torch.equal(head_pass.activations, head_activations)
    assert torch.equal(backbone_pass.output, backbone_output)


def test_received_tensors_are_computed_on_the_wire_layout() -> None:
    """A channels-last tensor (what the NHWC loader's permute produces) gives the same bits as the
    contiguous one the split-step wire delivers, at both receiving cuts."""
    config = path_cnn_v1_config(norm="group")
    generator = torch.Generator().manual_seed(0)
    smashed = torch.randn(4, *config.head_output_shape, generator=generator)
    labels = torch.randint(0, config.num_classes, (4,), generator=generator)
    channels_last = smashed.to(memory_format=torch.channels_last)
    assert not channels_last.is_contiguous() and torch.equal(channels_last, smashed)

    backbone, tail = build_backbone(config), build_tail(config).eval()  # eval: no dropout draws
    (wire_output, _), (local_output, local_pass) = (backbone_forward(backbone, x) for x in (smashed, channels_last))
    assert local_pass.received.is_contiguous()
    assert torch.equal(local_output, wire_output)

    wire_loss = tail_forward(tail, wire_output, labels).loss
    local_loss = tail_forward(tail, local_output.to(memory_format=torch.channels_last), labels).loss
    assert torch.equal(local_loss, wire_loss)
