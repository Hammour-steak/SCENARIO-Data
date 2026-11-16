#!/usr/bin/env python3
"""Render a bound generic-scene manifest with parallel Blender workers."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.core.paths import resolve_project_path as project_path
from tools.rendering.blender_worker_environment import (
    build_egl_device_selector,
    isolated_blender_environment,
)
from tools.rendering.video_encoding import video_has_expected_frame_count

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLENDER = PROJECT_ROOT / "runtime/blender-3.4.0-linux-x64/blender"


def select_sweep_kind(
    root: Path,
    samples: list[dict[str, Any]],
    sweep_kind: str | None,
) -> list[dict[str, Any]]:
    """Select base or derived records by their metadata sweep kind."""
    if sweep_kind is None:
        return samples
    return [
        sample
        for sample in samples
        if load_json(project_path(root, str(sample["metadata_path"])))["sweep"]["kind"]
        == sweep_kind
    ]


def reusable_render_record(
    root: Path,
    output_root: Path,
    sample: dict[str, Any],
    metadata_path: Path,
    metadata: dict[str, Any],
    record: dict[str, Any],
    gpu: int,
) -> bool:
    render = metadata["visualization"]["render"]
    frame_dir = project_path(root, render["inspection_frame_dir"])
    trajectory_path = project_path(root, metadata["trajectory"]["path"])
    inspection_frames = [
        project_path(root, value) for value in record.get("inspection_frames", [])
    ]
    expected_inspection_frames = [int(value) for value in render["inspection_frames"]]
    expected_inspection_paths = [
        frame_dir / f"frame_{frame:04d}.png" for frame in expected_inspection_frames
    ]
    log_path = output_root / "logs" / f"{sample['scene_id']}.log"
    egl_marker = f"SCENARIO-Data EGL selector: CUDA device {gpu} "
    egl_verified = bool(record.get("egl_device_verified")) or (
        log_path.is_file()
        and egl_marker in log_path.read_text(encoding="utf-8", errors="replace")
    )
    reusable = (
        str(record.get("scene_id")) == str(sample["scene_id"])
        and project_path(root, str(record.get("metadata_path"))) == metadata_path
        and project_path(root, str(record.get("trajectory_path"))) == trajectory_path
        and inspection_frames == expected_inspection_paths
        and all(
            frame.parent == frame_dir
            and frame.is_file()
            and frame.stat().st_size > 0
            for frame in inspection_frames
        )
        and egl_verified
    )
    if not reusable:
        return False
    video_path = project_path(root, render["video_path"])
    expected_frame_count = int(render["frame_end"]) - int(render["frame_start"]) + 1
    if not (
        project_path(root, str(record.get("video_path"))) == video_path
        and video_path.is_file()
        and video_path.stat().st_size > 0
        and video_has_expected_frame_count(video_path, expected_frame_count)
    ):
        return False
    return True


def worker(
    root: str,
    blender: str,
    script: str,
    output_root: str,
    sample: dict[str, Any],
    gpu: int,
    selector_path: str,
    resume: bool,
) -> dict[str, Any]:
    project_root = Path(root)
    metadata_path = project_path(project_root, str(sample["metadata_path"]))
    metadata = load_json(metadata_path)
    record_path = Path(output_root) / "frames" / str(sample["scene_id"]) / "render_record.json"
    if resume and record_path.is_file():
        record = load_json(record_path)
        if reusable_render_record(
            project_root,
            Path(output_root),
            sample,
            metadata_path,
            metadata,
            record,
            gpu,
        ):
            if not record.get("egl_device_verified"):
                record["egl_device_verified"] = True
                write_json(record_path, record)
            return {
                "scene_id": str(sample["scene_id"]),
                "ok": True,
                "returncode": 0,
                "egl_device_verified": True,
                "log_path": None,
                "render_record": record,
                "reused": True,
            }
    record_path.unlink(missing_ok=True)
    project_path(
        project_root, metadata["visualization"]["render"]["video_path"]
    ).unlink(missing_ok=True)
    command = [
        blender,
        "-b",
        "--python",
        script,
        "--",
        "--metadata",
        str(metadata_path),
    ]
    with isolated_blender_environment(gpu, Path(selector_path)) as (
        environment,
        selector_marker,
    ):
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    log_path = Path(output_root) / "logs" / f"{sample['scene_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(completed.stdout, encoding="utf-8")
    record = load_json(record_path) if completed.returncode == 0 and record_path.exists() else None
    selector_verified = selector_marker in completed.stdout
    if record is not None:
        record["egl_device_verified"] = selector_verified
        write_json(record_path, record)
    ok = completed.returncode == 0 and record is not None and selector_verified
    return {
        "scene_id": str(sample["scene_id"]),
        "ok": ok,
        "returncode": completed.returncode,
        "gpu": gpu,
        "egl_device_verified": selector_verified,
        "log_path": str(log_path),
        "render_record": record,
        "reused": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--sweep-kind",
        choices=("base", "sweep"),
        help="Render only base samples or only sweep samples.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete render outputs that already exist.",
    )
    parser.add_argument(
        "--result-manifest",
        type=Path,
        help="Summary path; defaults to OUTPUT_ROOT/render_manifest.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    root = PROJECT_ROOT
    manifest_path = project_path(root, args.manifest)
    manifest = load_json(manifest_path)
    samples = select_sweep_kind(root, list(manifest["samples"]), args.sweep_kind)
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise SystemExit("--gpus must contain at least one id")
    output_root_value = Path(str(manifest["output_root"]))
    output_root = (
        output_root_value
        if output_root_value.is_absolute()
        else root / output_root_value
    ).resolve()
    result_manifest_path = project_path(
        root,
        args.result_manifest or output_root / "render_manifest.json",
    )
    selector_path = build_egl_device_selector(root)
    script = PROJECT_ROOT / "tools/rendering/render_pybullet_rigid.py"
    jobs = [
        (
            str(root),
            str(BLENDER),
            str(script),
            str(output_root),
            sample,
            gpus[index % len(gpus)],
            str(selector_path),
            bool(args.resume),
        )
        for index, sample in enumerate(samples)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(lambda values: worker(*values), jobs))
    records.sort(key=lambda record: record["scene_id"])
    failures = [record for record in records if not record["ok"]]
    summary = {
        "sample_count": len(records),
        "failure_count": len(failures),
        "records": records,
    }
    write_json(result_manifest_path, summary)
    print(f"render manifest: {result_manifest_path}")
    print(f"rendered={len(records) - len(failures)} failures={len(failures)}")
    if failures:
        print(json.dumps(failures[:5], indent=2, ensure_ascii=True))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
