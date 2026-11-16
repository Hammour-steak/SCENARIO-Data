#!/usr/bin/env python3
"""Simulate and audit every scene in a base or sweep manifest."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.physics.pybullet_backend_dispatcher import dispatch_simulation


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def worker_context() -> multiprocessing.context.BaseContext:
    """Start every PyBullet worker with a fresh native-library state."""
    return multiprocessing.get_context("spawn")


def group_samples_by_schema(
    root: Path, samples: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Keep distinct PyBullet adapters out of the same long-lived worker."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        metadata = load_json(root / str(sample["metadata_path"]))
        groups[str(schema_value(metadata.get("schema_version", "")))].append(sample)
    return dict(groups)


def manifest_samples(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    schema = str(schema_value(manifest.get("schema_version", "")))
    if schema == "scenario_pybullet_base_manifest":
        return list(manifest["samples"])
    if schema == "scenario_two_object_base_manifest":
        return list(manifest["records"])
    return [
        {"scene_id": record["scene_id"], "metadata_path": record["path"]}
        for record in manifest["records"]
    ]


def prepare_output_root(output_root: Path, allow_existing: bool) -> None:
    if output_root.exists() and any(output_root.iterdir()) and not allow_existing:
        raise ValueError(f"output root is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)


def worker(
    root: str, output_root: str, sample: dict[str, Any]
) -> dict[str, Any]:
    project_root = Path(root)
    metadata_path = project_root / str(sample["metadata_path"])
    output_dir = Path(output_root) / str(sample["scene_id"])
    try:
        return {
            "ok": True,
            **dispatch_simulation(metadata_path, output_dir, project_root),
        }
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {
            "ok": False,
            "scene_id": str(sample["scene_id"]),
            "metadata_path": str(metadata_path),
            "error": str(exc),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--allow-existing-output",
        action="store_true",
        help="Write into an output directory that already holds results.",
    )
    parser.add_argument(
        "--allow-audit-rejections",
        action="store_true",
        help="Exit successfully when scenes fail their audit, so the caller can resample them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    samples = manifest_samples(load_json(args.manifest.resolve()))
    output_root = args.output_root.resolve()
    prepare_output_root(output_root, args.allow_existing_output)
    records = []
    schema_groups = group_samples_by_schema(root, samples)
    for schema in sorted(schema_groups):
        group = schema_groups[schema]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(max(1, args.workers), len(group)),
            mp_context=worker_context(),
        ) as executor:
            records.extend(
                executor.map(
                    worker,
                    [str(root)] * len(group),
                    [str(output_root)] * len(group),
                    group,
                )
            )
    records.sort(key=lambda record: str(record["scene_id"]))
    rejected = [record for record in records if record.get("ok") and not record.get("audit_passed")]
    errors = [record for record in records if not record.get("ok")]
    failed_checks = Counter(
        check for record in rejected for check in record.get("failed_checks", [])
    )
    output_path = output_root / "manifest.json"
    write_json(output_path, {"sample_count": len(records), "records": records})
    print(f"simulation manifest: {output_path}")
    print(f"passed={len(records) - len(rejected) - len(errors)} rejected={len(rejected)} errors={len(errors)}")
    if failed_checks:
        print(json.dumps(dict(failed_checks), indent=2, ensure_ascii=True))
    if errors:
        print(json.dumps(errors[:5], indent=2, ensure_ascii=True))
    if errors or (rejected and not args.allow_audit_rejections):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
