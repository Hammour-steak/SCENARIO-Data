#!/usr/bin/env python3
"""Load the registry of fixture and asset scene backends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from tools.core.schema import schema_value


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path("configs/specialized_scene_backends.json")
FIELDS = ("pipeline", "source_schema_version", "sweep_branch", "renderer_id", "renderer_script")


def load_specialized_backends(
    root: Path = PROJECT_ROOT, *, object_count: int | None = None,
) -> list[dict[str, Any]]:
    document = json.loads((root / REGISTRY).read_text(encoding="utf-8"))
    result = []
    for source in document["records"]:
        counts = list(source.get("dynamic_object_counts", [object_count]))
        if object_count is None or object_count in counts:
            result.append({field: source[field] for field in FIELDS})
    return result


def specialized_by_pipeline(root: Path = PROJECT_ROOT, *, object_count: int | None = None) -> dict[str, dict[str, Any]]:
    return {record["pipeline"]: record for record in load_specialized_backends(root, object_count=object_count)}


def specialized_by_schema(root: Path = PROJECT_ROOT) -> dict[str, dict[str, Any]]:
    return {
        schema_value(record["source_schema_version"]): record
        for record in load_specialized_backends(root)
    }
