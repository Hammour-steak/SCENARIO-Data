# Generation guide

Run every command from the repository root. `python3 pipeline/generate.py --help`
lists all options, and the [scene rules](RULEBOOK.md) describe the scenes.

## Setup

Install `python3-venv`, `gcc`, `libegl1-mesa-dev` and an NVIDIA driver first.
`--setup`, or `--setup-only` without generation, creates `.venv`, installs
`requirements.txt`, downloads Blender 3.4.0 into `runtime/` and fetches the
assets. [runtime_downloads.json](../assets/manifests/runtime_downloads.json)
lists the Objaverse and Sketchfab models, the Poly Haven textures and HDRIs and
the marble-run track. The runtime archive adds the collision meshes and the
source pool, a set of released one-object scenes whose objects and hosts the
two- and three-object scenes reuse. Sketchfab downloads need
`SKETCHFAB_API_TOKEN`, and files that are already in place are reused.

## Generate

`--objects` takes `1`, `2`, `3` or `all`, and `--count` sets the number of base
videos per object count. Each base comes with 12 sweep videos. The count is
split over the scene families, so one-, two- and three-object runs need at least
24, 10 and 9 bases.

```bash
python3 pipeline/generate.py --objects all --count 100 --run-id demo \
  --output outputs/demo --plan-only
```

`--plan-only` prints the plan without generating. Repeat a command with
`--resume` to continue an interrupted run. Generation runs in the foreground, so
start long runs in tmux or a job scheduler.

## Output

`--output` must be `outputs` or a directory under it. For
`--objects 3 --run-id demo --output outputs/demo` the files go to three places.

| Path | Contents |
|---|---|
| `datasets/demo_three_object/` | Sampled scenes and simulation results |
| `outputs/demo_three_object/` | Render intermediates |
| `outputs/demo/three_object/` | Final dataset |

The [dataset format](../dataset/README.md) describes the final files.

## Entry points

`generate.py` calls one entry point per object count. Each takes `--count` and
`--seed`, and `--work-id` and `--release-root` in place of `--run-id` and
`--output`, where `--release-root` names the object-count directory, such as
`outputs/demo/three_object`.

```bash
.venv/bin/python -m tools.cli.generate_one_object_dataset --help
.venv/bin/python -m tools.cli.generate_two_object_dataset --help
.venv/bin/python -m tools.cli.generate_three_object_dataset --help
```
