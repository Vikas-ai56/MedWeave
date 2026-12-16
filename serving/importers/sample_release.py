"""A small real release for experiments (used by the harness, `serving/harness`): PathCNN, ONNX, one Head and Tail per site, seeded and untrained.

Untrained weights are fine here: the harness measures how the serving system behaves, not how good the
model is, and the import still runs the full parity check against PyTorch. An untrained model has no
recorded test accuracy, so its accuracy is held to 0.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from serving.contract import Criticality, FileFormat, ReleaseManifest
from serving.importers import find_adapter, import_backbone, import_plugs
from serving.importers.adapters.path_cnn import CONFIG
from serving.release import assemble
from split_learning.backbone import build_backbone
from split_learning.checkpoint import save_backbone_checkpoint
from split_learning.head import build_head
from split_learning.tail import build_tail


def build_release(folder: Path, sites: Sequence[str], max_batch: int = 1, images: int = 16) -> tuple[Path, Path]:
    """Write the release under `folder/release` and the test images to `folder/images.npz`; return both paths."""
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / "images.npz"
    pictures = np.random.default_rng(0).integers(0, 256, (images, 28, 28, 3), dtype=np.uint8)
    np.savez(data, test_images=pictures, test_labels=(np.arange(images) % 9).reshape(-1, 1).astype(np.uint8))
    adapter = find_adapter("path_cnn_v1-group")
    release = folder / "release"
    torch.manual_seed(0)
    backbone = folder / "backbone.pt"
    save_backbone_checkpoint(backbone, build_backbone(CONFIG).state_dict(), "v0")
    import_backbone(
        adapter, file_format=FileFormat.ONNX, model_name="pathmnist", checkpoint=backbone, release=release, max_batch=max_batch
    )
    for seed, site in enumerate(sites, start=1):
        torch.manual_seed(seed)
        checkpoint = folder / f"{site}.pt"
        torch.save({"head": build_head(CONFIG).state_dict(), "tail": build_tail(CONFIG).state_dict()}, checkpoint)
        report = import_plugs(
            adapter,
            file_format=FileFormat.ONNX,
            site_id=site,
            checkpoint=checkpoint,
            backbone_checkpoint=backbone,
            data=data,
            release=release,
            training_accuracy=0.0,
        )
        if not report.passed:
            raise RuntimeError(f"the release for {site} failed its parity check")
    manifest: ReleaseManifest = assemble(release, Criticality.CRITICAL, datetime.now(UTC))
    (release / "release.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return release, data
