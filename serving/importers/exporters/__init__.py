"""Exporters by file format: each turns a torch module into the bytes of one part file.

A new format is one module here, one entry in `EXPORTERS`, and one runner in `serving/artifacts`. Each
exporter module is imported only when its format is used, so the TensorRT libraries are needed only on
the machine that builds TensorRT parts. Design: docs/inference/02-artifacts-and-importer.md.
"""

import importlib

from torch import nn

from serving.contract import FileFormat, TensorSpecs
from serving.importers.adapter import ImporterError

EXPORTERS = {
    FileFormat.ONNX: "serving.importers.exporters.onnx_exporter:export_onnx",
    FileFormat.TORCH_EXPORT: "serving.importers.exporters.torch_exporter:export_torch",
    FileFormat.TENSORRT: "serving.importers.exporters.tensorrt_exporter:export_tensorrt",
    FileFormat.TORCH_TENSORRT: "serving.importers.exporters.torch_tensorrt_exporter:export_torch_tensorrt",
}


def export_part(
    file_format: FileFormat, module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs, max_batch: int = 1
) -> bytes:
    if max_batch > 1 and file_format != FileFormat.ONNX:
        raise ImporterError(f"only ONNX parts can run several requests at once, not {file_format}")
    module_name, function_name = EXPORTERS[file_format].split(":")
    try:
        exporter = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise ImporterError(f"exporting {file_format} parts needs {error.name!r}, which is not installed here") from error
    export = getattr(exporter, function_name)
    return export(module, inputs, outputs, max_batch) if max_batch > 1 else export(module, inputs, outputs)
