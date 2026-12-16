"""Build a TensorRT engine from the part's ONNX export, with TF32 off so results stay within the parity
tolerance. Run it on the GPU type and TensorRT version that will serve the part: an engine runs nowhere
else. TensorRT takes a uint8 input only straight into a cast, so a Head with uint8 inputs must cast them
first; otherwise the parser refuses the export with TensorRT's own message."""

import tensorrt as trt
from torch import nn

from serving.artifacts.tensorrt_runner import LOGGER
from serving.contract import TensorSpecs
from serving.importers.adapter import ImporterError
from serving.importers.exporters.onnx_exporter import export_onnx


def export_tensorrt(module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs) -> bytes:
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse(export_onnx(module, inputs, outputs)):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise ImporterError(f"TensorRT cannot read the part's ONNX export: {errors}")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise ImporterError("TensorRT could not build an engine for this part")
    return bytes(engine)
