"""How a served part is stored: its file format, and the file's name in a release folder.

Each format has one runner in `serving/artifacts` and one exporter in `serving/importers/exporters`.
TensorRT engines run only on the GPU type and TensorRT version that built them. Design:
docs/inference/02-artifacts-and-importer.md.
"""

from enum import StrEnum


class FileFormat(StrEnum):
    ONNX = "onnx"
    TORCH_EXPORT = "torch-export"
    TENSORRT = "tensorrt"
    TORCH_TENSORRT = "torch-tensorrt"


FILE_SUFFIXES = {
    FileFormat.ONNX: ".onnx",
    FileFormat.TORCH_EXPORT: ".pt2",
    FileFormat.TENSORRT: ".engine",
    FileFormat.TORCH_TENSORRT: ".pt2",
}


def part_file_name(name: str, file_format: FileFormat) -> str:
    return f"{name}{FILE_SUFFIXES[file_format]}"
