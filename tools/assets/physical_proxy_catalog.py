"""Load the physical proxy catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from tools.core.json_io import read_json as load_json
from tools.core.json_io import read_jsonl


def load_catalog(
    root: Path, manifest_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = load_json(manifest_path)
    records = read_jsonl(root / str(manifest["records_path"]))
    return manifest, records


def records_by_id(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(record["asset_id"]): record for record in records}
