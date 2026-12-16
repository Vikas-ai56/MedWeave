"""ONNX parts, run on CPU with ONNX Runtime.

`OnnxRunner.load` refuses a file in which any tensor points to a separate data file, because ONNX Runtime
reads one from the working directory even when the model comes from bytes (measured). It builds the
session from the bytes with basic graph optimisation and no custom ops, then compares the file's
declared input and output names, types and shapes with the specs. One session may run on several
threads at once. Design: docs/inference/02-artifacts-and-importer.md.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Self

import numpy as np
import onnx
import onnxruntime as ort
from google.protobuf.message import DecodeError

from serving.artifacts.runner import ModelFileError, check_declared
from serving.contract import DType, TensorSpecs

ONNX_TYPES = {DType.FLOAT32: "tensor(float)", DType.UINT8: "tensor(uint8)", DType.INT64: "tensor(int64)"}


class OnnxRunner:
    def __init__(self, session: ort.InferenceSession, inputs: TensorSpecs, outputs: TensorSpecs) -> None:
        self.session = session
        self.inputs = inputs
        self.outputs = outputs

    @classmethod
    def load(cls, data: bytes, inputs: TensorSpecs, outputs: TensorSpecs) -> Self:
        try:
            model = onnx.ModelProto.FromString(data)
        except DecodeError as error:
            raise ModelFileError(f"not an ONNX file: {error}") from error
        external = [tensor.name for tensor in model_tensors(model) if tensor.data_location == onnx.TensorProto.EXTERNAL]
        if external:
            raise ModelFileError(f"weights must be inside the file, found separate data for {external}")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
        check_declared("inputs", declared(session.get_inputs()), expected(inputs))
        check_declared("outputs", declared(session.get_outputs()), expected(outputs))
        return cls(session, inputs, outputs)

    def run(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        names = [spec.name for spec in self.outputs]
        results = self.session.run(names, {spec.name: arrays[spec.name] for spec in self.inputs})
        return dict(zip(names, results, strict=True))


def declared(arguments: Sequence[ort.NodeArg]) -> list[tuple[str, str, tuple[int, ...]]]:
    return [(argument.name, argument.type, tuple(argument.shape)) for argument in arguments]


def expected(specs: TensorSpecs) -> list[tuple[str, str, tuple[int, ...]]]:
    return [(spec.name, ONNX_TYPES[spec.dtype], spec.shape) for spec in specs]


def model_tensors(model: onnx.ModelProto) -> Iterator[onnx.TensorProto]:
    yield from graph_tensors(model.graph)
    for function in model.functions:
        for node in function.node:
            yield from node_tensors(node)


def graph_tensors(graph: onnx.GraphProto) -> Iterator[onnx.TensorProto]:
    yield from graph.initializer
    for sparse in graph.sparse_initializer:
        yield from (sparse.values, sparse.indices)
    for node in graph.node:
        yield from node_tensors(node)


def node_tensors(node: onnx.NodeProto) -> Iterator[onnx.TensorProto]:
    for attribute in node.attribute:
        if attribute.HasField("t"):
            yield attribute.t
        yield from attribute.tensors
        sparse_tensors = [attribute.sparse_tensor] if attribute.HasField("sparse_tensor") else []
        for sparse in [*sparse_tensors, *attribute.sparse_tensors]:
            yield from (sparse.values, sparse.indices)
        subgraphs = [attribute.g] if attribute.HasField("g") else []
        for subgraph in [*subgraphs, *attribute.graphs]:
            yield from graph_tensors(subgraph)
