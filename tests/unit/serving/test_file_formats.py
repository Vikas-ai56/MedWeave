"""Every file format has a runner class and an exporter function that exist, checked without importing them,
because the TensorRT ones need libraries that only GPU machines have."""

import ast
import importlib.util
from pathlib import Path

import pytest

from serving.artifacts.runner import RUNNERS
from serving.contract import FileFormat, part_file_name
from serving.importers import EXPORTERS


@pytest.mark.parametrize(
    ("file_format", "registry"),
    [(file_format, registry) for registry in ("runner", "exporter") for file_format in FileFormat],
)
def test_every_format_has_a_runner_and_an_exporter_that_exist(file_format, registry):
    target = (RUNNERS if registry == "runner" else EXPORTERS)[file_format]
    module_name, attribute = target.split(":")
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin is not None, target
    tree = ast.parse(Path(spec.origin).read_text())
    defined = {node.name for node in tree.body if isinstance(node, ast.ClassDef | ast.FunctionDef)}
    assert attribute in defined, target


def test_a_part_file_name_carries_its_format_suffix():
    names = {file_format: part_file_name("tile", file_format) for file_format in FileFormat}
    assert names == {
        FileFormat.ONNX: "tile.onnx",
        FileFormat.TORCH_EXPORT: "tile.pt2",
        FileFormat.TENSORRT: "tile.engine",
        FileFormat.TORCH_TENSORRT: "tile.pt2",
    }
