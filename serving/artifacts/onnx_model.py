"""One ONNX file, run on CPU with onnxruntime, refused unless it is exactly what its card says.

`OnnxModel.load` checks, in order:
1. the SHA-256 of the bytes, before anything parses them;
2. that no tensor points to a separate data file, because onnxruntime reads one from the working directory
   even when the model comes from bytes (measured);
3. after building the session from the bytes with basic graph optimisation and no custom ops, that the
   declared inputs and outputs equal the given specs.
One session may run on several threads at once. Design: docs/inference/02-artifacts-and-importer.md.
"""

import hashlib
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import onnx
import onnxruntime as ort
from google.protobuf.message import DecodeError

from serving.contract import DType, TensorSpecs

ONNX_TYPES = {DType.FLOAT32: "tensor(float)", DType.UINT8: "tensor(uint8)", DType.INT64: "tensor(int64)"}


class ModelFileError(ValueError):
    pass


class OnnxModel:
    def __init__(self, session: ort.InferenceSession, inputs: TensorSpecs, outputs: TensorSpecs) -> None:
        self.session = session
        self.inputs = inputs
        self.outputs = outputs

    @classmethod
    def load(cls, data: bytes, sha256: str, inputs: TensorSpecs, outputs: TensorSpecs) -> "OnnxModel":
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ModelFileError("the file's SHA-256 does not match its card")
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
        check_declared("inputs", session.get_inputs(), inputs)
        check_declared("outputs", session.get_outputs(), outputs)
        return cls(session, inputs, outputs)

    def run(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        names = [spec.name for spec in self.outputs]
        results = self.session.run(names, {spec.name: arrays[spec.name] for spec in self.inputs})
        return dict(zip(names, results, strict=True))


def check_declared(side: str, declared: Sequence[ort.NodeArg], specs: TensorSpecs) -> None:
    found = [(arg.name, arg.type, tuple(arg.shape)) for arg in declared]
    expected = [(spec.name, ONNX_TYPES[spec.dtype], spec.shape) for spec in specs]
    if found != expected:
        raise ModelFileError(f"the model's {side} {found} differ from the card's {expected}")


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
