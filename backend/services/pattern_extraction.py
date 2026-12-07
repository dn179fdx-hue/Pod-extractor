"""Mode B — pattern extraction.

Planned implementation (Phase 2): OpenCV pipeline that isolates the
printed artwork from the garment (color clustering, contour detection,
edge cleanup) and exports a transparent PNG.
"""
from __future__ import annotations

from pathlib import Path


def run(source: Path, destination: Path) -> Path:
    raise NotImplementedError("Pattern extraction is scheduled for Phase 2.")
