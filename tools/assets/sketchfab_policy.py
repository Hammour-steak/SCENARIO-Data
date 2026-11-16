"""License policy for Sketchfab downloads."""

from __future__ import annotations

from typing import Any


def noai_declared(model: dict[str, Any]) -> bool:
    """Return whether the model metadata declares a NoAI restriction."""

    searchable = [str(model.get("name", "")), str(model.get("description", ""))]
    searchable.extend(
        str(tag.get("name", "")) if isinstance(tag, dict) else str(tag)
        for tag in model.get("tags", [])
    )
    return "noai" in " ".join(searchable).lower().replace("-", "")
