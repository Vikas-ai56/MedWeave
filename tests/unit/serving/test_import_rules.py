"""Import rules: the contract needs only stdlib and pydantic; only importers reach training code; each
runtime library is imported only by its own runner or exporter, so a machine needs only what it serves."""

import ast
import sys
from pathlib import Path

SERVING = Path(__file__).resolve().parents[3] / "serving"
TRAINING_PACKAGES = {"split_learning", "institution_data"}
RUNTIME_LIBRARIES = {
    "onnx": {"artifacts/onnx_runner.py"},
    "onnxruntime": {"artifacts/onnx_runner.py"},
    "torch": {"artifacts/torch_runner.py", "importers"},
    "tensorrt": {"artifacts/tensorrt_runner.py", "importers/exporters/tensorrt_exporter.py"},
    "cuda": {"artifacts/tensorrt_runner.py"},
    "torch_tensorrt": {"importers/exporters/torch_tensorrt_exporter.py"},
}


def imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add("serving" if node.level else node.module)
    return roots


def source_files(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*.py") if "_pb2" not in path.name]


def test_the_contract_imports_only_the_standard_library_pydantic_and_itself():
    for path in source_files(SERVING / "contract"):
        for name in imported_roots(path):
            root = name.split(".")[0]
            allowed = root in sys.stdlib_module_names or root == "pydantic" or name.startswith("serving.contract")
            assert allowed, f"{path.relative_to(SERVING.parent)} imports {name}"


def test_serving_never_imports_the_coordinator():
    for path in source_files(SERVING):
        offending = {name for name in imported_roots(path) if name.split(".")[0] == "coordinator"}
        assert not offending, f"{path.relative_to(SERVING.parent)} imports {offending}"


def test_only_importers_touch_training_code():
    for path in source_files(SERVING):
        if "importers" in path.relative_to(SERVING).parts:
            continue
        offending = {name for name in imported_roots(path) if name.split(".")[0] in TRAINING_PACKAGES}
        assert not offending, f"{path.relative_to(SERVING.parent)} imports {offending}"


def test_each_runtime_library_is_imported_only_where_it_runs_or_exports_parts():
    for path in source_files(SERVING):
        relative = path.relative_to(SERVING).as_posix()
        for name in imported_roots(path):
            allowed = RUNTIME_LIBRARIES.get(name.split(".")[0])
            if allowed is not None:
                assert any(relative == place or relative.startswith(f"{place}/") for place in allowed), (
                    f"serving/{relative} imports {name}"
                )
