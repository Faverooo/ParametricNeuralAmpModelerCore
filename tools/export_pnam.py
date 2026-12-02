"""Run the PNAM exporter from ParametricNAM-Training."""

import os
from pathlib import Path
import runpy


def training_exporter() -> Path:
    sibling = Path(__file__).resolve().parents[2] / "ParametricNAM-Training"
    exporter = Path(os.environ.get("PNAM_TRAINING_DIR", sibling)) / "export_pnam.py"
    if not exporter.is_file():
        raise FileNotFoundError("PNAM export requires ParametricNAM-Training. Set PNAM_TRAINING_DIR to its folder.")
    return exporter


def export(checkpoint_path: Path, profile_path: Path, output_path: Path) -> None:
    runpy.run_path(str(training_exporter()))["export"](checkpoint_path, profile_path, output_path)


if __name__ == "__main__":
    runpy.run_path(str(training_exporter()), run_name="__main__")
