"""Mode A — background removal.

Planned implementation (Phase 2): ``rembg`` with the u2net model, ONNX
runtime only (no PyTorch), model files cached in ``storage/models``.
"""
from __future__ import annotations

from pathlib import Path


def run(source: Path, destination: Path) -> Path:
    raise NotImplementedError("Background removal is scheduled for Phase 2.")
