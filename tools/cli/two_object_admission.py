"""Simulate two-object bases, resample rejected ones and derive their sweep groups."""

from __future__ import annotations

import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from tools.cli.dataset_generation import Layout, run, run_once
from tools.core.json_io import read_json, write_json_atomic_sorted


PHYSICS_SWEEP_CONFIG = Path("configs/two_object_physics_sweep.json")
SWEEP_TARGET_OBJECT_INDICES = (0,)


@dataclass(frozen=True)
class AdmittedManifests:
    base: Path
    base_physics: Path
    sweep_metadata: Path
    sweep_physics: Path
    base_bound: Path


def _physics_rejections(
    manifest_path: Path,
    generic_scene_ids: set[str],
    *,
    sweep: bool,
) -> list[dict[str, str]]:
    """Return the generic bases to resample; stop on errors and on failed sweeps."""

    records = read_json(manifest_path)["records"]
    errors = [record for record in records if not record.get("ok")]
    rejected = [
        record
        for record in records
        if record.get("ok") and not record.get("audit_passed")
    ]
    if errors:
        summary = [
            f"{record.get('scene_id')}: {record.get('error', 'unknown error')}"
            for record in errors[:3]
        ]
        raise RuntimeError(f"two-object simulation failed: {summary}")

    if sweep and rejected:
        summary = [str(record["scene_id"]) for record in rejected[:3]]
        raise RuntimeError(f"two-object sweep simulation failed its audit: {summary}")

    failures: dict[str, list[str]] = defaultdict(list)
    for record in rejected:
        scene_id = str(record.get("scene_id", ""))
        if scene_id not in generic_scene_ids:
            raise RuntimeError(
                f"fixture scene failed its physics audit: {scene_id}"
            )
        failed_checks = [str(value) for value in record.get("failed_checks", [])]
        failures[scene_id].extend(failed_checks or ["trajectory_audit"])
    return [
        {
            "scene_id": scene_id,
            "error": ", ".join(sorted(set(checks))),
        }
        for scene_id, checks in sorted(failures.items())
    ]


def _generic_scene_ids(base_manifest: Path) -> set[str]:
    return {
        str(record["scene_id"])
        for record in read_json(base_manifest)["records"]
        if str(record.get("family")) == "generic"
    }


def _replace_failed_generic(
    *,
    root: Path,
    generic_manifest: Path,
    failure_manifest: Path,
    output_root: Path,
    resume: bool,
) -> Path:
    output_manifest = output_root / "manifest.json"
    run_once(
        [
            sys.executable,
            "-m",
            "tools.sampling.resample_two_object_scenes",
            "--base-manifest",
            str(generic_manifest),
            "--failure-manifest",
            str(failure_manifest),
            "--output-dir",
            str(output_root),
        ],
        completion=output_manifest,
        resume=resume,
    )
    return output_manifest


def _run_physics_batch(
    *,
    root: Path,
    source_manifest: Path,
    output_root: Path,
    workers: int,
    resume: bool,
) -> Path:
    command = [
        sys.executable,
        "-m",
        "tools.physics.run_pybullet_batch",
        "--manifest",
        str(source_manifest),
        "--output-root",
        str(output_root),
        "--workers",
        str(workers),
        "--allow-audit-rejections",
    ]
    if resume:
        command.append("--allow-existing-output")
    result = output_root / "manifest.json"
    run_once(command, completion=result, resume=resume)
    return result


def _camera_failure_manifest(
    *,
    root: Path,
    render_root: Path,
    generic_manifest: Path,
    base_physics: Path,
    workers: int,
) -> Path | None:
    bound = render_root / "generic" / "bound_manifest.json"
    failure = render_root / "generic" / "failure_manifest.json"
    if bound.is_file():
        return None
    if failure.is_file():
        return failure
    source = read_json(generic_manifest)
    generic_ids = {str(sample["scene_id"]) for sample in source["samples"]}
    physics = read_json(base_physics)
    records = [record for record in physics["records"] if str(record["scene_id"]) in generic_ids]
    physics_manifest = render_root / "generic" / "physics_manifest.json"
    write_json_atomic_sorted(physics_manifest, {
        "source_manifest": str(generic_manifest.resolve()),
        "records": records,
    })
    command = [
        sys.executable,
        "-m",
        "tools.rendering.bind_pybullet_visuals",
        "--manifest",
        str(physics_manifest),
        "--output-root",
        str(render_root / "generic"),
        "--workers",
        str(workers),
    ]
    completed = run(command, check=False)
    if completed.returncode == 0 and bound.is_file():
        return None
    if failure.is_file():
        return failure
    raise subprocess.CalledProcessError(completed.returncode, command)


def admit_two_object_groups(
    *,
    root: Path,
    layout: Layout,
    initial_generic_manifest: Path,
    specialized_manifest: Path,
    physics_workers: int,
    camera_workers: int,
    max_attempts: int,
    resume: bool,
) -> AdmittedManifests:
    """Admit groups of a base and its 12 sweeps of object_a, resampling rejected bases."""

    stable = AdmittedManifests(
        base=layout.base_manifest,
        base_physics=layout.base_dataset / "physics" / "manifest.json",
        sweep_metadata=layout.sweep_metadata / "manifest.json",
        sweep_physics=layout.sweep_physics / "manifest.json",
        base_bound=layout.base_render / "generic" / "bound_manifest.json",
    )
    if all(path.is_file() for path in asdict(stable).values()):
        return stable

    admission_root = layout.base_dataset.parent / "admission"
    camera_root = layout.base_render.parent / "admission"
    current_generic = initial_generic_manifest
    for attempt in range(max_attempts):
        attempt_name = f"attempt_{attempt:02d}"
        attempt_root = admission_root / attempt_name

        def next_generic(failure_manifest: Path) -> Path:
            if attempt + 1 >= max_attempts:
                raise RuntimeError(
                    "two-object admission found no valid scenes within its attempts"
                )
            return _replace_failed_generic(
                root=root,
                generic_manifest=current_generic,
                failure_manifest=failure_manifest,
                output_root=(
                    admission_root
                    / f"attempt_{attempt + 1:02d}"
                    / "generic"
                ),
                resume=resume,
            )

        base_manifest = attempt_root / "base" / "manifest.json"
        run_once(
            [
                sys.executable,
                "-m",
                "tools.sampling.assemble_two_object_base",
                "--generic-manifest",
                str(current_generic),
                "--specialized-manifest",
                str(specialized_manifest),
                "--output",
                str(base_manifest),
            ],
            completion=base_manifest,
            resume=resume,
        )
        generic_ids = _generic_scene_ids(base_manifest)
        base_physics = _run_physics_batch(
            root=root,
            source_manifest=base_manifest,
            output_root=attempt_root / "base" / "physics",
            workers=physics_workers,
            resume=resume,
        )
        failures = _physics_rejections(base_physics, generic_ids, sweep=False)
        if failures:
            failure_path = attempt_root / "base_failures.json"
            write_json_atomic_sorted(failure_path, {"failures": failures})
            current_generic = next_generic(failure_path)
            continue

        attempt_render = camera_root / attempt_name
        camera_failure = _camera_failure_manifest(
            root=root,
            render_root=attempt_render,
            generic_manifest=current_generic,
            base_physics=base_physics,
            workers=min(camera_workers, len(generic_ids)),
        )
        if camera_failure is not None:
            current_generic = next_generic(camera_failure)
            continue
        base_bound = attempt_render / "generic" / "bound_manifest.json"

        sweep_metadata_root = attempt_root / "sweep" / "metadata"
        sweep_metadata = sweep_metadata_root / "manifest.json"
        run_once(
            [
                sys.executable,
                "-m",
                "tools.sampling.derive_physics_sweep",
                "--base-manifest",
                str(base_manifest),
                "--config",
                str(root / PHYSICS_SWEEP_CONFIG),
                "--target-object-index",
                str(SWEEP_TARGET_OBJECT_INDICES[0]),
                "--output-dir",
                str(sweep_metadata_root),
            ],
            completion=sweep_metadata,
            resume=resume,
        )
        sweep_physics = _run_physics_batch(
            root=root,
            source_manifest=sweep_metadata,
            output_root=attempt_root / "sweep" / "physics",
            workers=physics_workers,
            resume=resume,
        )
        _physics_rejections(sweep_physics, generic_ids, sweep=True)
        for source, destination in (
            (base_manifest, stable.base),
            (base_physics, stable.base_physics),
            (sweep_metadata, stable.sweep_metadata),
            (sweep_physics, stable.sweep_physics),
            (base_bound, stable.base_bound),
        ):
            write_json_atomic_sorted(destination, read_json(source))
        return stable
    raise RuntimeError(
        f"two-object admission did not converge after {max_attempts} attempts"
    )
