#!/usr/bin/env python3
"""Pin each Blender job to one GPU through an EGL device selector."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator


def build_egl_device_selector(root: Path) -> Path:
    """Compile the selector library unless an up-to-date build exists."""
    source = root / "tools/native/scenario_egl_device.c"
    output = root / "runtime/egl_device_selector/libscenario_egl_device.so"
    if output.is_file() and output.stat().st_mtime >= source.stat().st_mtime:
        return output
    compiler = shutil.which(os.environ.get("CC", "gcc"))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.so")
    command = [
        compiler,
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(source),
        "-o",
        str(temporary),
        "-lEGL",
        "-ldl",
    ]
    subprocess.run(command, cwd=root, check=True)
    temporary.replace(output)
    return output


@contextlib.contextmanager
def isolated_blender_environment(
    gpu: int, selector_path: Path
) -> Iterator[tuple[dict[str, str], str]]:
    marker = f"SCENARIO-Data EGL selector: CUDA device {gpu} "
    with tempfile.TemporaryDirectory(prefix="scenario_blender_") as runtime:
        runtime_root = Path(runtime)
        environment = dict(os.environ)
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        environment.pop("HIP_VISIBLE_DEVICES", None)
        environment["SCENARIO_EGL_CUDA_DEVICE"] = str(gpu)
        existing_preload = environment.get("LD_PRELOAD")
        environment["LD_PRELOAD"] = str(selector_path)
        if existing_preload:
            environment["LD_PRELOAD"] += f":{existing_preload}"
        environment["HOME"] = str(runtime_root / "home")
        environment["XDG_CACHE_HOME"] = str(runtime_root / "cache")
        environment["XDG_CONFIG_HOME"] = str(runtime_root / "config")
        environment["XDG_DATA_HOME"] = str(runtime_root / "data")
        environment["TMPDIR"] = str(runtime_root / "tmp")
        for key in (
            "HOME",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "TMPDIR",
        ):
            Path(environment[key]).mkdir(parents=True, exist_ok=True)
        yield environment, marker
