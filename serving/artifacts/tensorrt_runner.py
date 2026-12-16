"""TensorRT engine parts, run with TensorRT and CUDA (cuda-python) only, without PyTorch.

An engine runs only on the GPU type and TensorRT version that built it; TensorRT refuses any other, and so
does `load`. Code embedded in an engine is never allowed to run (`engine_host_code_allowed` is False). A
runner holds one execution context and one set of GPU buffers for the life of the process (one deployment
serves one release) and runs one request at a time. TensorRT keeps one logger per process, so every
TensorRT call here and in the exporter uses `LOGGER`. Design: docs/inference/02-artifacts-and-importer.md.
"""

import threading
from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from serving.artifacts.runner import ModelFileError, check_declared
from serving.contract import DType, TensorSpec, TensorSpecs

TENSORRT_TYPES = {DType.FLOAT32: trt.DataType.FLOAT, DType.UINT8: trt.DataType.UINT8, DType.INT64: trt.DataType.INT64}
LOGGER = trt.Logger(trt.Logger.WARNING)


class TensorRtRunner:
    def __init__(self, runtime: trt.Runtime, engine: trt.ICudaEngine, inputs: TensorSpecs, outputs: TensorSpecs) -> None:
        self.runtime = runtime
        self.engine = engine
        self.inputs = inputs
        self.outputs = outputs
        self.context = engine.create_execution_context()
        self.stream = cuda_result(cudart.cudaStreamCreate())
        self.buffers = {spec.name: cuda_result(cudart.cudaMalloc(spec.nbytes)) for spec in (*inputs, *outputs)}
        for name, buffer in self.buffers.items():
            self.context.set_tensor_address(name, int(buffer))
        self.lock = threading.Lock()

    @classmethod
    def load(cls, data: bytes, inputs: TensorSpecs, outputs: TensorSpecs) -> Self:
        runtime = trt.Runtime(LOGGER)
        runtime.engine_host_code_allowed = False
        engine = runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise ModelFileError("TensorRT cannot load this engine with this GPU and TensorRT version")
        check_declared("inputs", declared(engine, trt.TensorIOMode.INPUT), expected(inputs))
        check_declared("outputs", declared(engine, trt.TensorIOMode.OUTPUT), expected(outputs))
        return cls(runtime, engine, inputs, outputs)

    def run(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        sources = [host_array(spec, arrays[spec.name]) for spec in self.inputs]
        results = {spec.name: np.empty(spec.shape, np.dtype(spec.dtype.value)) for spec in self.outputs}
        with self.lock:
            for spec, source in zip(self.inputs, sources, strict=True):
                copy_to_device = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
                cuda_result(
                    cudart.cudaMemcpyAsync(
                        self.buffers[spec.name], source.ctypes.data, spec.nbytes, copy_to_device, self.stream
                    )
                )
            if not self.context.execute_async_v3(self.stream):
                raise RuntimeError("TensorRT could not run the engine")
            for spec in self.outputs:
                copy_to_host = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
                cuda_result(
                    cudart.cudaMemcpyAsync(
                        results[spec.name].ctypes.data, self.buffers[spec.name], spec.nbytes, copy_to_host, self.stream
                    )
                )
            cuda_result(cudart.cudaStreamSynchronize(self.stream))
        return results


def host_array(spec: TensorSpec, array: np.ndarray) -> np.ndarray:
    if array.dtype != np.dtype(spec.dtype.value) or array.shape != spec.shape:
        raise ValueError(f"{spec.name} must be {spec.dtype} {spec.shape}, got {array.dtype} {array.shape}")
    return np.ascontiguousarray(array)


def declared(engine: trt.ICudaEngine, mode: trt.TensorIOMode) -> list[tuple[str, Any, tuple[int, ...]]]:
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    return [
        (name, engine.get_tensor_dtype(name), tuple(engine.get_tensor_shape(name)))
        for name in names
        if engine.get_tensor_mode(name) == mode
    ]


def expected(specs: TensorSpecs) -> list[tuple[str, Any, tuple[int, ...]]]:
    return [(spec.name, TENSORRT_TYPES[spec.dtype], spec.shape) for spec in specs]


def cuda_result(result: tuple[Any, ...]) -> Any:
    error, *values = result
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA call failed: {error}")
    return values[0] if values else None
