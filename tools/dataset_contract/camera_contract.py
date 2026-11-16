"""Camera clipping values shared by rendering and publication."""

from __future__ import annotations

from typing import Any, Mapping


def camera_clipping_range(camera: Mapping[str, Any]) -> tuple[float, float]:
    """Return the near and far clipping distances, with the renderer defaults."""
    return float(camera.get("clip_start_m", 0.03)), float(camera.get("clip_end_m", 100.0))
