# Scene rules

This page summarizes how the pipeline builds one-, two- and three-object scenes.
The configuration files at the end hold the exact settings.

## Sweep groups

Every sweep group is built in the same steps.

1. Sample a motion, an environment and the objects, place the objects and set
   their initial velocities for the planned motion.
2. Simulate the base scene and check that the motion matches the plan.
3. Choose a camera that keeps every object and its contacts in view.
4. Change the mass, friction or restitution of `object_a` to obtain 12 sweep
   scenes and simulate them.
5. Render the base and its sweeps with the base camera.

A base that fails a check is sampled again with a new seed.

## Objects, simulation and rendering

Every moving object has a visual mesh for rendering and a collision proxy for
simulation. A proxy is a sphere, a box, a cylinder or a compound of these
shapes, and static tables and rooms can also collide through exact meshes. The
generic object set has 84 Objaverse models, and real-asset scenes add Sketchfab
objects and supports such as tables, desks and workbenches.

PyBullet simulates 4 seconds, and after the first frame only gravity and contact
drive the motion. Generic scenes raise the step rate for small objects, and
fixture scenes such as billiards keep their own calibrated settings. The physics
check confirms the planned motion, for example that a pushed box slides, a
sphere rolls or an object leaves its support at the edge, and the camera check
keeps every object visible and large enough together with the slope, wall or
edge that shapes its motion. Blender 3.4 renders 97 frames at 1280 × 720 and
24 fps with EEVEE.

## One-object scenes

One object, `object_a`, moves.

| Family | Scenes |
|---|---|
| `generic` | Procedural floors and tabletops, flat or with a ramp, channel, tray or pedestal |
| `asset` | Real supports with drops, pushes and edge exits |
| `billiards` | One ball rolling freely or rebounding from a rail |
| `passive_pinball` | One ball falling through a peg field |
| `marble_run` | One marble running along a chain of tracks |

The generic family has 11 motions.

| Motion | Description |
|---|---|
| `slide_push_1obj` | Pushed along the support |
| `roll_or_slide_1obj` | Rolling or sliding |
| `wall_impact_1obj` | Hitting a wall |
| `edge_fall_1obj` | Leaving the support edge and falling |
| `drop_fall_1obj` | Dropping onto the support |
| `projectile_1obj` | Thrown horizontally |
| `arc_projectile_1obj` | Thrown on a rising arc |
| `slope_slide_down_1obj` | Moving down a slope |
| `slope_slide_up_1obj` | Moving up a slope and then back or onward |
| `ramp_to_flat_1obj` | Running off a ramp onto a flat surface |
| `bounce_1obj` | Bouncing |

## Two-object scenes

Two objects, `object_a` and `object_b`, move, and sweeps change `object_a`.
Objects and host scenes come from the source pool of released one-object scenes.

| Family | Scenes |
|---|---|
| `generic` | Collisions on floors, tabletops and gentle slopes, airborne collisions and independent controls |
| `billiards` | Two balls in a direct, glancing or opposed collision |
| `passive_pinball` | Two balls colliding above the peg field |
| `marble_run` | Two marbles colliding along the track |

The generic family has 12 motions.

| Motion | Description |
|---|---|
| `surface_hit_rest_2obj` | A hits a resting B |
| `surface_glancing_hit_rest_2obj` | A grazes a resting B |
| `surface_head_on_2obj` | A and B collide head-on |
| `surface_glancing_opposed_2obj` | A and B graze while moving toward each other |
| `surface_crossing_2obj` | A and B meet on crossing paths |
| `surface_catch_up_2obj` | A catches up with B |
| `air_drop_hit_supported_2obj` | A falls onto a resting B |
| `air_projectile_hit_supported_2obj` | A flies in an arc into a resting B |
| `air_air_collision_2obj` | A and B fly in arcs and collide in the air |
| `surface_single_independent_2obj` | A moves past a resting B without contact |
| `surface_dual_independent_2obj` | A and B both move and stay apart |
| `air_supported_independent_2obj` | A falls beside a resting B without contact |

## Three-object scenes

Three objects, `object_a`, `object_b` and `object_c`, move with the roles P, Q
and R, and sweeps change `object_a` in any of the three roles.

| Template | Contacts |
|---|---|
| `chain_transfer` | P hits Q, then Q hits R |
| `successive_hits` | P hits Q and then R |
| `converging_hits` | P and R both move into Q |
| `pair_control` | P hits Q while R moves in its own lane |

[three_object_generation.py](../tools/sampling/three_object_generation.py)
spreads these templates over spheres, mixed shapes, real objects, ramps, real
tables and the billiards, pinball and marble-run fixtures.

## Configuration files

| Topic | Files |
|---|---|
| Sampling | [one-object matrix](../configs/one_object_sampling_matrix.json), [two-object matrix](../configs/two_object_sampling_matrix.json), [three-object modes](../tools/sampling/three_object_generation.py) |
| Motion and environment pairing | [compatibility](../configs/compatibility.json), [semantic rules](../configs/asset_semantic_scene_rules.json) |
| Objects and collision proxies | [object profiles](../configs/physassets_core_object_profiles.json), [proxy registry](../configs/asset_proxy_registry.json), [catalog](../assets/proxies/catalog.json) |
| Supports and rooms | [scene kits](../configs/scene_kits.json), [scene visuals](../configs/scene_visual_profiles.json), [mesh scenes](../configs/scene_mesh_profiles.json) |
| Camera, materials and lighting | [visual sampling](../configs/visual_sampling.json), [camera solver](../tools/rendering/camera_solver.py) |
| Simulation | [generic backend](../configs/pybullet_backend.json), [pinball backend](../configs/passive_pinball_backend.json), [marble backend](../configs/marble_run_backend.json) |
| Sweep levels | [one object](../configs/physics_sweep.json), [two objects](../configs/two_object_physics_sweep.json), [three objects](../configs/three_object_physics_sweep.json) |
