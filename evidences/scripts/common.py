"""Shared paths, colours and writers for the evidence scripts. Run every script from the repository root."""

import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidences"
RAW, PROCESSED, FIGURES, TABLES = (EVIDENCE / name for name in ("raw", "processed", "figures", "tables"))

HOSPITALS = ("inst-1", "inst-2", "inst-3", "inst-4")
REGION = {"inst-1": "Mumbai", "inst-2": "Singapore", "inst-3": "Tokyo", "inst-4": "Sydney", "witness-w": "Seoul"}
# Okabe-Ito, colour-blind safe; one fixed colour per site across every figure.
SITE_COLOR = {"inst-1": "#0072B2", "inst-2": "#E69F00", "inst-3": "#009E73", "inst-4": "#CC79A7", "witness-w": "#999999"}


def label(site: str) -> str:
    return f"{site} ({REGION[site]})" if site in REGION else site


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


def style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })  # fmt: skip


def save_figure(fig: Any, stem: Path) -> list[Path]:
    """Vector PDF for LaTeX and a 300 dpi PNG, side by side."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=300)
    return paths
