#!/usr/bin/env python3
"""Give every asset sweep scene the camera rendered for its base scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json as load_json
from tools.core.paths import resolve_project_path as project_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    contents = json_bytes(value)
    if path.is_file() and path.read_bytes() == contents:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(contents)
    temporary.replace(path)


def indexed_records(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(record["scene_id"]): record for record in manifest["records"]}


def rendered_base_cameras(
    root: Path, base_manifest: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    cameras: dict[str, dict[str, Any]] = {}
    for scene_id, record in indexed_records(base_manifest).items():
        frame_dir = project_path(
            root, record["render_output"]["inspection_frame_dir"]
        )
        camera = load_json(frame_dir / "render_record.json")["camera"]
        cameras[scene_id] = {
            "position_m": camera["position_m"],
            "target_m": camera["target_m"],
            "focal_length_mm": camera["focal_length_mm"],
            "focus_span_m": camera.get("focus_span_m"),
        }
    return cameras


def freeze_cameras(
    root: Path, manifest_path: Path, base_manifest_path: Path
) -> dict[str, int]:
    root = root.resolve()
    manifest_path = project_path(root, manifest_path)
    base_manifest_path = project_path(root, base_manifest_path)

    records = indexed_records(load_json(manifest_path))
    cameras = rendered_base_cameras(root, load_json(base_manifest_path))

    updates: dict[Path, dict[str, Any]] = {}
    for record in records.values():
        metadata_path = project_path(root, record["metadata_path"])
        metadata = load_json(metadata_path)
        metadata["camera_binding"] = cameras[str(metadata["sweep"]["parent_scene_id"])]
        updates[metadata_path] = metadata

    for path, metadata in updates.items():
        write_json(path, metadata)
    return {
        "group_count": len(cameras),
        "sample_count": len(records),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(freeze_cameras(PROJECT_ROOT, args.manifest, args.base_manifest), indent=2))


if __name__ == "__main__":
    main()
