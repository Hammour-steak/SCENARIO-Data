#!/usr/bin/env python3
"""Render a manifest of asset or fixture scenes with parallel Blender workers."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.core.paths import resolve_project_path as project_path
from tools.rendering.blender_worker_environment import (
    build_egl_device_selector,
    isolated_blender_environment,
)
from tools.rendering.video_encoding import video_has_expected_frame_count
from tools.physics.specialized_backend_registry import specialized_by_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLENDER = PROJECT_ROOT / "runtime/blender-3.4.0-linux-x64/blender"
EVIDENCE_CONTRACT = "scenario_specialized_render_evidence"


def renderer_scripts() -> dict[str, str]:
    result = {
        record["renderer_id"]: record["renderer_script"]
        for record in specialized_by_pipeline().values()
    }
    result["two_object_specialized"] = "tools/rendering/render_two_object_specialized_scene.py"
    return result


def render_samples_are_reusable(
    metadata: dict[str, Any], render_record: dict[str, Any]
) -> bool:
    schema = str(schema_value(metadata.get("schema_version", "")))
    required = schema in {
        "scenario_passive_pinball_scene",
        "scenario_marble_run_scene",
    } or metadata.get("render", {}).get("evidence_contract") == EVIDENCE_CONTRACT
    if not required:
        return True
    declared = metadata.get("render", {}).get("samples")
    return declared is not None and int(
        render_record.get("render_samples", -1)
    ) == int(declared)


def reusable_render_record(
    root: Path,
    output: Path,
    source_record: dict[str, Any],
    metadata_path: Path,
    metadata: dict[str, Any],
    frame_dir: Path,
    video_path: Path,
    render_record: dict[str, Any],
    gpu: int,
) -> bool:
    inspection_frames = [
        project_path(root, value)
        for value in render_record.get("inspection_frames", [])
    ]
    log_path = output / "logs" / f"{source_record['scene_id']}.log"
    egl_marker = f"SCENARIO-Data EGL selector: CUDA device {gpu} "
    egl_verified = bool(render_record.get("egl_device_verified")) or (
        log_path.is_file()
        and egl_marker in log_path.read_text(encoding="utf-8", errors="replace")
    )
    frame_count = int(
        metadata.get("simulation", {}).get("time", {}).get(
            "frame_count", metadata["physics"].get("frame_count")
        )
    )
    expected_frames = [
        frame_dir / f"frame_{frame:04d}.png"
        for frame in (1, (frame_count + 1) // 2, frame_count)
    ]
    return (
        str(render_record.get("scene_id")) == str(source_record["scene_id"])
        and project_path(root, str(render_record.get("metadata_path")))
        == metadata_path
        and project_path(root, str(render_record.get("video_path"))) == video_path
        and video_has_expected_frame_count(video_path, frame_count)
        and inspection_frames == expected_frames
        and all(
            frame.parent == frame_dir
            and frame.is_file()
            and frame.stat().st_size > 0
            for frame in inspection_frames
        )
        and render_samples_are_reusable(metadata, render_record)
        and egl_verified
    )


def render_source_records(root: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    records = [dict(record) for record in manifest.get("records", manifest.get("samples"))]
    for record in records:
        if "scene_id" not in record:
            metadata = load_json(project_path(root, record["metadata_path"]))
            record["scene_id"] = str(metadata["scene_id"])
    return records


def worker(
    root: Path,
    blender: Path,
    script: Path,
    record: dict[str, Any],
    output: Path,
    gpu: int,
    selector_path: Path,
    resume: bool,
) -> dict[str, Any]:
    metadata_path = project_path(root, record["metadata_path"])
    metadata = load_json(metadata_path)
    render_output = record.get("render_output", metadata["render"])
    frame_dir = project_path(root, render_output["inspection_frame_dir"])
    video_path = project_path(root, render_output["video_path"])
    render_record_path = frame_dir / "render_record.json"
    if resume and render_record_path.is_file() and video_path.is_file():
        render_record = load_json(render_record_path)
        if reusable_render_record(
            root,
            output,
            record,
            metadata_path,
            metadata,
            frame_dir,
            video_path,
            render_record,
            gpu,
        ):
            if not render_record.get("egl_device_verified"):
                render_record["egl_device_verified"] = True
                write_json(render_record_path, render_record)
            return {
                "scene_id": record["scene_id"],
                "ok": True,
                "returncode": 0,
                "egl_device_verified": True,
                "log_path": None,
                "render_record": render_record,
                "reused": True,
            }
    render_record_path.unlink(missing_ok=True)
    video_path.unlink(missing_ok=True)
    command = [
        str(blender),
        "-b",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--",
        "--metadata",
        str(metadata_path),
        "--video-path",
        str(video_path),
        "--inspection-frame-dir",
        str(frame_dir),
    ]
    with isolated_blender_environment(gpu, selector_path) as (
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
    log_path = output / "logs" / f"{record['scene_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(completed.stdout, encoding="utf-8")
    render_record = (
        load_json(render_record_path)
        if completed.returncode == 0 and render_record_path.is_file()
        else None
    )
    selector_verified = selector_marker in completed.stdout
    if render_record is not None:
        render_record["egl_device_verified"] = selector_verified
        write_json(render_record_path, render_record)
    ok = completed.returncode == 0 and render_record is not None and selector_verified
    return {
        "scene_id": record["scene_id"],
        "ok": ok,
        "returncode": completed.returncode,
        "gpu": gpu,
        "egl_device_verified": selector_verified,
        "log_path": str(log_path),
        "render_record": render_record,
        "reused": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--renderer", required=True)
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
    output = project_path(root, manifest.get("output_root", manifest_path.parent))
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise SystemExit("--gpus must contain at least one id")
    renderers = renderer_scripts()
    if args.renderer not in renderers:
        raise ValueError(f"unknown renderer: {args.renderer}")
    script = (root / renderers[args.renderer]).resolve()
    selector_path = build_egl_device_selector(root)
    source_records = render_source_records(root, manifest)
    jobs = [
        (
            root,
            BLENDER,
            script,
            record,
            output,
            gpus[index % len(gpus)],
            selector_path,
            args.resume,
        )
        for index, record in enumerate(source_records)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(lambda values: worker(*values), jobs))
    failures = [record for record in records if not record["ok"]]
    summary = {
        "sample_count": len(records),
        "failure_count": len(failures),
        "records": records,
    }
    result_manifest = (
        project_path(root, args.result_manifest)
        if args.result_manifest is not None
        else output / "render_manifest.json"
    )
    write_json(result_manifest, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))
    if failures:
        print(json.dumps(failures[:5], indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
