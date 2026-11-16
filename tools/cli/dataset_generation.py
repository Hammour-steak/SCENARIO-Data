"""Layout, subprocess and publication helpers shared by the dataset generators."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tools.core.paths import safe_scene_id
from tools.release.base_release_view import PipelineSpec, build_view as build_base_view
from tools.release.layout import dataset_directory_name, release_roots
from tools.release.sweep_release_view import build_view as build_sweep_view


CODE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("assets/source_pool/generation")
SOURCE_MANIFEST = SOURCE_ROOT / "datasets/one_object/release/metadata_manifest.json"
RELEASED_BASE_MANIFEST = Path("assets/source_pool/released/base/manifest.json")


@dataclass(frozen=True)
class Layout:
    base_dataset: Path
    base_manifest: Path
    sweep_metadata: Path
    sweep_physics: Path
    source_release: Path
    base_render: Path
    sweep_render: Path
    canonical_release: Path


def generation_layout(
    root: Path,
    work_id: str,
    release_root: Path,
    *,
    object_count: int,
) -> Layout:
    work_id = safe_scene_id(work_id)
    root = root.resolve()
    canonical = release_root if release_root.is_absolute() else root / release_root
    canonical = canonical.resolve()
    expected_name = dataset_directory_name(object_count)
    if (
        canonical.name != expected_name
        or (root / "outputs").resolve() not in canonical.parents
    ):
        raise ValueError(
            f"the dataset output must be an outputs/.../{expected_name} directory"
        )
    work_output = (root / "outputs" / work_id).resolve()
    if (
        work_output == canonical
        or work_output in canonical.parents
        or canonical in work_output.parents
    ):
        raise ValueError("the work and dataset output directories must not overlap")
    base_dataset = root / "datasets" / work_id / "base"
    return Layout(
        base_dataset=base_dataset,
        base_manifest=base_dataset / "manifest.json",
        sweep_metadata=root / "datasets" / work_id / "sweep" / "metadata",
        sweep_physics=root / "datasets" / work_id / "sweep" / "physics",
        source_release=root / "datasets" / work_id / "release",
        base_render=root / "outputs" / work_id / "base",
        sweep_render=root / "outputs" / work_id / "sweep",
        canonical_release=canonical,
    )


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, cwd=CODE_ROOT, check=check)


def run_once(
    command: list[str],
    *,
    completion: Path,
    resume: bool,
) -> None:
    if completion.is_file():
        if not resume:
            raise FileExistsError(f"stage already exists; pass --resume: {completion}")
        return
    run(command)


def publish_dataset(
    *,
    release_project_root: Path,
    release_manifest: Path,
    release_root: Path,
    pipeline_specs: Iterable[PipelineSpec],
    workers: int,
    resume: bool,
    expected_object_count: int,
) -> dict[str, Any]:
    base_root, sweep_root = release_roots(release_root)
    base_exists = base_root.exists() or base_root.is_symlink()
    sweep_exists = sweep_root.exists() or sweep_root.is_symlink()
    if (base_exists or sweep_exists) and not resume:
        raise FileExistsError(f"dataset already exists; pass --resume: {release_root}")
    specs = list(pipeline_specs)
    base = sweep = "already published"
    if not base_exists:
        base = build_base_view(
            release_project_root=release_project_root,
            release_manifest=release_manifest,
            output=base_root,
            pipeline_specs=specs,
            expected_object_count=expected_object_count,
        )
    if not sweep_exists:
        sweep = build_sweep_view(
            release_project_root=release_project_root,
            release_manifest=release_manifest,
            base_root=base_root,
            output=sweep_root,
            pipeline_specs=specs,
            workers=workers,
            resume=resume,
            expected_object_count=expected_object_count,
        )
    return {"release_root": str(release_root), "base": base, "sweep": sweep}
