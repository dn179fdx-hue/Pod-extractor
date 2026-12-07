"""Registry describing the two extraction modes shown in the UI."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

from backend.services import background_removal, pattern_extraction

Handler = Callable[[object, object], object]


@dataclass(frozen=True)
class ModeSpec:
    id: str
    name: str
    description: str
    available: bool
    handler: Handler

    def public(self) -> dict:
        data = asdict(self)
        data.pop("handler")
        return data


MODES: dict[str, ModeSpec] = {
    "background": ModeSpec(
        id="background",
        name="Tách nền (Mode A)",
        description="Xoá nền ảnh chụp bằng ONNX local. Gọi POST /api/extract/local.",
        available=True,
        handler=background_removal.run,
    ),
    "pattern": ModeSpec(
        id="pattern",
        name="Trích xuất họa tiết (Mode B)",
        description="AI dựng lại họa tiết trên áo thành hình phẳng nền trắng, tách nền local. Gọi POST /api/extract/mode-b.",
        available=True,
        handler=pattern_extraction.run,
    ),
}
