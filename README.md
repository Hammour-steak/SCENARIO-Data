<div align="center">

# SCENARIO-Data

**Data pipeline · Dataset · Benchmark**

[![Method](https://img.shields.io/badge/Method-SCENARIO-2874A6)](https://github.com/Hammour-steak/SCENARIO)
[![Pipeline](https://img.shields.io/badge/Component-Data%20Pipeline-6C3483)](pipeline)
[![Dataset](https://img.shields.io/badge/Component-Dataset-C97A40)](dataset)
[![Benchmark](https://img.shields.io/badge/Component-Benchmark-138D75)](benchmark)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Data-FFD21E)](https://huggingface.co/datasets/Hammour/SCENARIO-Data)

</div>

SCENARIO-Data generates the training videos of
[SCENARIO](https://github.com/Hammour-steak/SCENARIO) and defines its benchmark,
SCENARIO-Bench. It simulates rigid-body scenes with PyBullet, renders them with
Blender and changes one physical parameter of one object at a time to make sweep
videos.

| Component | Contents | Entry |
| --- | --- | --- |
| **Data pipeline** | Scene sampling, simulation, rendering and publication | [`pipeline/`](pipeline) |
| **Dataset** | File layout and sample format | [`dataset/`](dataset) |
| **Benchmark** | The 180 test videos, protocol and sweep score | [`benchmark/`](benchmark) |

## Benchmark

SCENARIO-Bench has 60 sweep groups. Each group holds a base video and two sweep
videos that set one parameter of one object to a lower and a higher value. One-,
two- and three-object scenes contribute 20 groups each, and every video lasts
4 seconds at 24 fps.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Hammour/SCENARIO-Data",
    repo_type="dataset",
    revision="f62cba06772ed0c04ea1ffe63a2ad2f11e6e78ee",
    allow_patterns=["benchmark/**"],
    local_dir="scenario-data",
)
```

```bash
python3 benchmark/validate.py --release scenario-data/benchmark
```

The [benchmark guide](benchmark/README.md) describes the files and metrics, and
the [sweep score](benchmark/SWEEP_SCORE.md) measures how a video
responds to a parameter change.

## Generate data

Generation runs on Linux x86_64 with Python 3.10 or newer, GCC, the EGL
development libraries and an NVIDIA driver.

```bash
git clone https://github.com/Hammour-steak/SCENARIO-Data.git
cd SCENARIO-Data

python3 pipeline/generate.py --setup --objects all --count 100 --gpus 0 \
  --run-id demo --output outputs/demo
```

`--setup` creates `.venv` and installs the Python packages, Blender 3.4.0 and the
runtime assets. Sketchfab models need a
[Sketchfab API token](https://sketchfab.com/settings/password) in
`SKETCHFAB_API_TOKEN`.

`--count 100` asks for 100 base videos per object count, and each base video
comes with 12 sweep videos, so this command produces 3,900 videos. Repeat it
with `--resume` to continue an interrupted run.

```text
outputs/demo/
  one_object/{base,sweep}/<family>/<scene_id>/
  two_object/{base,sweep}/<family>/<scene_id>/
  three_object/{base,sweep}/<family>/<scene_id>/
```

Each sample directory holds `metadata.json`, `trajectory.npz` and a 1280 × 720
`video.mp4` with 97 frames at 24 fps. The [generation guide](pipeline/README.md)
covers the options and the [dataset format](dataset/README.md) describes the
files.

## Repository layout

```text
pipeline/     Generation command, guide and scene rules
dataset/      Dataset format
benchmark/    Selection, protocol, validator and sweep score
tools/        Sampling, simulation, rendering and publication code
configs/      Physics, scene, rendering and sampling settings
assets/       Asset indexes, collision proxies and attribution
tests/        Unit tests
```

The code is MIT licensed. Third-party models, textures and HDRIs keep their own
licenses (CC BY 4.0 or CC0), listed with their authors in
[THIRD_PARTY_ASSETS.json](assets/THIRD_PARTY_ASSETS.json).
