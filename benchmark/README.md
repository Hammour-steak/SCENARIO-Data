# Benchmark

[SCENARIO](https://github.com/Hammour-steak/SCENARIO) ·
[SCENARIO-Data](../README.md) · [Selection](selection.json)

SCENARIO-Bench evaluates video generation from a first frame and the physical
conditions of a simulated scene. Every method receives the same first frame,
prompt and seed, and its video is compared with the simulated ground truth.

## Selection

| Moving objects | Base videos | Sweep groups | Sweep videos | Total |
| --- | ---: | ---: | ---: | ---: |
| One | 20 | 20 | 40 | 60 |
| Two | 20 | 20 | 40 | 60 |
| Three | 20 | 20 | 40 | 60 |
| **All** | **60** | **60** | **120** | **180** |

Each sweep group has a base video and two sweep videos that set one parameter of
`object_a` to a lower and a higher value. The groups cover 22 mass, 19 friction
and 19 restitution sweeps.

[selection.json](selection.json) lists the 180 cases with IDs such as
`001_1obj_base`, `001_1obj_low` and `001_1obj_high`. Groups 001 to 020 hold
one-object scenes, 021 to 040 two-object scenes and 041 to 060 three-object
scenes. Each entry records the object IDs, the changed `parameter`, its
`target_object_id` and its `value`.

```bash
python3 benchmark/validate.py
python3 benchmark/validate.py --release /path/to/scenario-data/benchmark
```

The first command checks the selection and the second a downloaded release.

## Metrics

Every output is aligned to a common 720 × 415 view at 12 fps, and the 48 frames
after the first are scored with PSNR, SSIM, LPIPS and FVD over the full frame
and with PSNR, SSIM and LPIPS in the object and contact regions. The
[sweep score](SWEEP_SCORE.md) measures whether a generated video changes with a
parameter as the ground truth does. The
[SCENARIO evaluation guide](https://github.com/Hammour-steak/SCENARIO/blob/main/docs/EVALUATION.md)
runs and scores the methods.
