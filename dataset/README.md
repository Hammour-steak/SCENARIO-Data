# Dataset format

SCENARIO-Data stores its videos by object count. The
[generation guide](../pipeline/README.md) explains how to produce them, and the
[benchmark](../benchmark/README.md) selects its 180 test videos from these
samples.

## Layout

Each object count has a `base/` directory with the base videos and a `sweep/`
directory with their sweep videos.

```text
one_object/
  base/
    manifest.json
    <family>/manifest.json
    <family>/<scene_id>/{metadata.json,trajectory.npz,video.mp4}
    fixtures/
    fixture_assets/
    assets/attribution_manifest.json
  sweep/
    manifest.json
    group_manifest.json
    <family>/  fixtures/  fixture_assets/  assets/
```

The families are `generic`, `billiards`, `passive_pinball` and `marble_run`, and
one-object scenes add `asset`. The top-level `manifest.json` records units,
coordinate frames and the camera model, and each `<family>/manifest.json` lists
its samples. `fixtures/` and `fixture_assets/` hold the static collision
geometry of the scenes, and `assets/attribution_manifest.json` lists the source,
author and license of the objects, supports, textures and HDRIs in the videos.

## Samples

Every sample directory holds three files.

- `video.mp4` has 97 frames of 1280 × 720 video at 24 fps covering 4 seconds,
  so frame k shows time k/24 s.
- `trajectory.npz` stores world-frame arrays indexed by frame and then object,
  namely `object_ids`, `time_s`, `position_m`, `quaternion_wxyz`,
  `linear_velocity_m_s`, `angular_velocity_rad_s` and `contact_count`. Row k
  matches video frame k.
- `metadata.json` describes the scene.

| Field | Contents |
|---|---|
| `schema_version` | `scenario_base_sample` or `scenario_sweep_sample` |
| `scene_id`, `group_id`, `family` | Sample ID, sweep group ID and scene family |
| `sweep` | In sweep samples, the changed `parameter`, `target_object_id`, `value` and `level_index` |
| `physics` | Duration, frame rate, simulation rate, gravity, solver and one entry per object with its collision proxy, mass, friction, restitution, damping, inertia and initial state |
| `visual` | Camera, environment, lighting and materials |
| `semantics` | Object labels and scene descriptions |
| `text` | A caption and the character span of each object mention |

Lengths are in meters, time in seconds, mass in kilograms and angles in radians
unless a field name gives another unit. The world frame is right-handed with +Z
up, and image coordinates start at the top-left corner.

`object_id` links an object across files. The values are `object_a`, `object_b`
and `object_c`, and the same IDs appear in `trajectory.npz`, `physics.objects`,
`semantics.objects`, `text.object_mentions` and `sweep.target_object_id`.

## Sweep groups

A sweep group holds one base video and 12 sweep videos. Each sweep video changes
`mass_kg`, `contact_friction` or `contact_restitution` of `object_a` and keeps
the geometry, initial states, other objects, appearance and camera of the base.
A mass change scales the inertia by the same factor.

Each parameter has five levels numbered 0 to 4. Level 2 is the base value, and
the sweep videos use levels 0, 1, 3 and 4. The ranges are set in the
`*physics_sweep.json` files in [configs](../configs).

A base sample is named `<group_id>__base`, and a sweep sample
`<group_id>__sweep_object_a_<parameter>_<level>`. `sweep/group_manifest.json`
lists every group with the paths of its base and sweep samples.
