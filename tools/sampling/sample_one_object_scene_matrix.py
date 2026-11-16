#!/usr/bin/env python3
"""Sample one-object scenes from the motion and environment matrix."""

from __future__ import annotations

import argparse
import copy
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json
from tools.sampling.sample_asset_proxy_scenes import proxy_volume_fill_ratio


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = PROJECT_ROOT / "configs/one_object_sampling_matrix.json"
GENERIC_MAX_ATTEMPTS = 8


def declared_paths(root: Path, entries: dict[str, Any]) -> dict[str, Path]:
    return {key: root / str(entries[key]) for key in sorted(entries)}


def module_name(root: Path, script: Path) -> str:
    relative = script.resolve().relative_to(root.resolve())
    return ".".join(relative.with_suffix("").parts)


def allocate_axis_counts(
    records: list[dict[str, Any]], count: int
) -> dict[str, int]:
    weight_total = sum(float(record["weight"]) for record in records)
    raw =[count * float(record["weight"]) / weight_total for record in records]
    floors = [math.floor(value) for value in raw]
    allocation = {
        str(record["id"]): value for record, value in zip(records, floors)
    }
    remainder = count - sum(floors)
    order = sorted(
        range(len(records)),
        key=lambda index: (-(raw[index] - floors[index]), index),
    )
    for index in order[:remainder]:
        allocation[str(records[index]["id"])] += 1
    for record in records:
        record_id = str(record["id"])
        minimum = int(record.get("minimum_per_batch", 0))
        while allocation[record_id] < minimum:
            donors = sorted(
                (
                    other
                    for other in records
                    if allocation[str(other["id"])]
                    > int(other.get("minimum_per_batch", 0))
                ),
                key=lambda other: (
                    -(
                        allocation[str(other["id"])]
                        - int(other.get("minimum_per_batch", 0))
                    ),
                    str(other["id"]),
                ),
            )
            donor_id = str(donors[0]["id"])
            allocation[donor_id] -= 1
            allocation[record_id] += 1
    return allocation


def repeated_cycle(values: list[str], count: int, rng: random.Random) -> list[str]:
    result: list[str] = []
    while len(result) < count:
        cycle = list(values)
        rng.shuffle(cycle)
        result.extend(cycle)
    return result[:count]


def least_used_choices(
    values: list[str],
    count: int,
    rng: random.Random,
    usage: Counter[str],
) -> list[str]:
    result = []
    for _ in range(count):
        minimum = min(usage[value] for value in values)
        candidates = [value for value in values if usage[value] == minimum]
        selected = str(rng.choice(candidates))
        usage[selected] += 1
        result.append(selected)
    return result


def compatible_quota_feasible(
    motion_counts: Counter[str],
    environments: list[dict[str, Any]],
    quotas: dict[str, int],
) -> bool:
    required_flow = sum(quotas.get(str(environment["id"]), 0) for environment in environments)
    if required_flow == 0:
        return True
    if required_flow > sum(motion_counts.values()):
        return False

    source = "__source__"
    sink = "__sink__"
    adjacency: dict[str, list[str]] = defaultdict(list)
    capacity: dict[tuple[str, str], int] = {}

    def add_edge(start: str, end: str, value: int) -> None:
        adjacency[start].append(end)
        adjacency[end].append(start)
        capacity[(start, end)] = value
        capacity[(end, start)] = 0

    for environment in environments:
        environment_id = str(environment["id"])
        quota = int(quotas.get(environment_id, 0))
        if quota <= 0:
            continue
        environment_node = f"environment:{environment_id}"
        add_edge(source, environment_node, quota)
        for motion in sorted(environment["motion_bindings"]):
            if motion_counts[motion] > 0:
                add_edge(environment_node, f"motion:{motion}", quota)
    for motion, available in sorted(motion_counts.items()):
        if available > 0:
            add_edge(f"motion:{motion}", sink, int(available))

    total_flow = 0
    while total_flow < required_flow:
        visited: set[str] = set()

        def augment(node: str, flow: int) -> int:
            if node == sink:
                return flow
            visited.add(node)
            for neighbor in adjacency[node]:
                residual = capacity[(node, neighbor)]
                if residual <= 0 or neighbor in visited:
                    continue
                pushed = augment(neighbor, min(flow, residual))
                if pushed:
                    capacity[(node, neighbor)] -= pushed
                    capacity[(neighbor, node)] += pushed
                    return pushed
            return 0

        pushed = augment(source, required_flow - total_flow)
        if not pushed:
            return False
        total_flow += pushed
    return True


def assign_environment_ids(
    motions: list[str],
    environments: list[dict[str, Any]],
    allocations: dict[str, int],
    declared_motion_ids: set[str],
    rng: random.Random,
) -> list[str]:
    assignment: list[str | None] = [None] * len(motions)
    usage: Counter[tuple[str, str]] = Counter()
    motion_counts = Counter(motions)
    specialized = sorted(
        (
            environment
            for environment in environments
            if set(environment["motion_bindings"]) != declared_motion_ids
        ),
        key=lambda environment: (
            len(environment["motion_bindings"]),
            str(environment["id"]),
        ),
    )
    catch_all_environment = next(
        environment
        for environment in environments
        if set(environment["motion_bindings"]) == declared_motion_ids
    )
    reserve_fraction = float(
        catch_all_environment.get("minimum_per_motion_fraction_of_batch", 0.0)
    )
    reserve_per_motion = math.floor(len(motions) * reserve_fraction)
    reserved_motion_counts = {
        motion: reserve_per_motion for motion in sorted(declared_motion_ids)
    }
    if sum(reserved_motion_counts.values()) > allocations[str(catch_all_environment["id"])]:
        raise ValueError("catch-all environment quota cannot satisfy motion reserves")
    for motion, reserved in reserved_motion_counts.items():
        if motion_counts[motion] < reserved:
            raise ValueError(f"motion allocation cannot satisfy catch-all reserve: {motion}")
        motion_counts[motion] -= reserved
    remaining_quotas = {
        str(environment["id"]): int(allocations[str(environment["id"])])
        for environment in specialized
    }
    if not compatible_quota_feasible(motion_counts, specialized, remaining_quotas):
        raise ValueError("compatible environment quotas have no feasible assignment")
    for environment in specialized:
        environment_id = str(environment["id"])
        compatible = set(environment["motion_bindings"])
        for _ in range(allocations[environment_id]):
            candidate_motions = [
                motion
                for motion in sorted(compatible)
                if motion_counts[motion] > 0
            ]
            tie_break = {
                motion: rng.random()
                for motion in candidate_motions
            }
            candidate_motions.sort(
                key=lambda motion: (
                    usage[(environment_id, motion)],
                    tie_break[motion],
                    motion,
                )
            )
            selected_motion = None
            for motion in candidate_motions:
                motion_counts[motion] -= 1
                remaining_quotas[environment_id] -= 1
                if compatible_quota_feasible(
                    motion_counts, specialized, remaining_quotas
                ):
                    selected_motion = motion
                    break
                motion_counts[motion] += 1
                remaining_quotas[environment_id] += 1
            candidates = [
                index
                for index, motion in enumerate(motions)
                if assignment[index] is None and motion == selected_motion
            ]
            selected_index = rng.choice(candidates)
            assignment[selected_index] = environment_id
            usage[(environment_id, selected_motion)] += 1
    catch_all_id = str(catch_all_environment["id"])
    return [catch_all_id if value is None else value for value in assignment]


def build_schedule(
    matrix: dict[str, Any],
    count: int,
    seed: int,
    profile_dynamic_eligibility: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    profile_dynamic_eligibility = profile_dynamic_eligibility or {}
    rng = random.Random(seed)
    motion_allocations = allocate_axis_counts(matrix["motion_intents"], count)
    environment_allocations = allocate_axis_counts(matrix["environments"], count)
    motions: list[str] = []
    for motion in matrix["motion_intents"]:
        motions.extend(
            [str(motion["id"])] * motion_allocations[str(motion["id"])]
        )
    rng.shuffle(motions)
    environment_ids = assign_environment_ids(
        motions,
        matrix["environments"],
        environment_allocations,
        set(motion_allocations),
        rng,
    )
    environments_by_id = {
        str(environment["id"]): environment
        for environment in matrix["environments"]
    }
    slots: list[dict[str, Any]] = []
    dynamic_usage: Counter[str] = Counter()
    profile_usage: Counter[tuple[str, str]] = Counter()
    for environment_id, environment in environments_by_id.items():
        selected_motion_records = [
            (index, motion)
            for index, (motion, selected_environment) in enumerate(
                zip(motions, environment_ids)
            )
            if selected_environment == environment_id
        ]
        selected_motions = [motion for _, motion in selected_motion_records]
        environment_count = len(selected_motions)
        profiles = []
        for motion in selected_motions:
            profile_pool = [
                str(value)
                for value in environment["motion_bindings"][motion]
            ]
            minimum = min(
                profile_usage[(environment_id, profile)]
                for profile in profile_pool
            )
            candidates = [
                profile
                for profile in profile_pool
                if profile_usage[(environment_id, profile)] == minimum
            ]
            profile = str(rng.choice(candidates))
            profile_usage[(environment_id, profile)] += 1
            profiles.append(profile)
        support_prop_pairs = environment.get("support_prop_pairs")
        support_dynamic_entries = environment.get("support_dynamic_entries")
        if support_prop_pairs:
            pair_values = repeated_cycle(
                [str(index) for index in range(len(support_prop_pairs))],
                environment_count,
                rng,
            )
            supports = [
                str(support_prop_pairs[int(index)]["support_asset_id"])
                for index in pair_values
            ]
            static_props = [
                str(support_prop_pairs[int(index)]["static_prop_asset_id"])
                for index in pair_values
            ]
            dynamic_pool_ids = [
                str(support_prop_pairs[int(index)]["dynamic_pool_id"])
                for index in pair_values
            ]
        elif support_dynamic_entries:
            entry_usage: Counter[int] = Counter()
            entry_values = []
            for profile in profiles:
                candidates = [
                    index
                    for index, entry in enumerate(support_dynamic_entries)
                    if profile in set(entry["profiles"])
                ]
                minimum =min(entry_usage[index] for index in candidates)
                least_used = [
                    index for index in candidates if entry_usage[index] == minimum
                ]
                selected = int(rng.choice(least_used))
                entry_usage[selected] += 1
                entry_values.append(str(selected))
            supports = [
                str(support_dynamic_entries[int(index)]["support_asset_id"])
                for index in entry_values
            ]
            static_props = ["none"] * environment_count
            dynamic_pool_ids = [
                str(support_dynamic_entries[int(index)]["dynamic_pool_id"])
                for index in entry_values
            ]
        else:
            supports = repeated_cycle(
                [
                    str(value)
                    for value in environment.get("support_asset_ids", ["none"])
                ],
                environment_count,
                rng,
            )
            static_props = ["none"] * environment_count
            dynamic_pool_ids = ["none"] * environment_count
        if any(value != "none" for value in dynamic_pool_ids):
            pools = environment["dynamic_pools"]
            dynamics = []
            for pool_id, profile in zip(dynamic_pool_ids, profiles):
                pool = [str(value) for value in pools[pool_id]]
                eligible = profile_dynamic_eligibility.get(profile)
                if eligible is not None:
                    pool = [value for value in pool if value in eligible]
                dynamics.extend(
                    least_used_choices(
                        pool,
                        1,
                        rng,
                        dynamic_usage,
                    )
                )
        else:
            dynamic_values = [
                str(value)
                for value in environment.get("dynamic_asset_ids", ["none"])
            ]
            if dynamic_values == ["none"]:
                dynamics = repeated_cycle(dynamic_values, environment_count, rng)
            else:
                dynamics = []
                for profile in profiles:
                    pool = dynamic_values
                    eligible = profile_dynamic_eligibility.get(profile)
                    if eligible is not None:
                        pool = [value for value in pool if value in eligible]
                    dynamics.extend(
                        least_used_choices(pool, 1, rng, dynamic_usage)
                    )
        for (
            (motion_slot_index, motion),
            profile,
            support_id,
            static_prop_id,
            dynamic_id,
        ) in zip(
            selected_motion_records, profiles, supports, static_props, dynamics
        ):
            slots.append(
                {
                    "_motion_slot_index": motion_slot_index,
                    "motion_intent": motion,
                    "environment_id": environment_id,
                    "generator": str(environment["generator"]),
                    "profile": profile,
                    "support_asset_id": None if support_id == "none" else support_id,
                    "static_prop_asset_id": (
                        None if static_prop_id == "none" else static_prop_id
                    ),
                    "dynamic_asset_id": None if dynamic_id == "none" else dynamic_id,
                }
            )
    slots.sort(key=lambda slot: int(slot.pop("_motion_slot_index")))
    for index, slot in enumerate(slots, start=1):
        slot["index"] = index
        slot["scene_id"] = (
            f"scenario1scene_{index:06d}_{slot['motion_intent']}_"
            f"{slot['environment_id']}"
        )
        slot["seed"] = rng.randrange(1, 2**31 - 1)
    return slots


def run(command: list[str], root: Path) -> None:
    completed = subprocess.run(
        command,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode:
        tail = "\n".join(completed.stdout.splitlines()[-30:])
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\n{tail}")


def generic_retry_seed(base_seed: int, slot_index: int, attempt_number: int) -> int:
    """Return a deterministic, slot-specific seed for a resampled candidate."""
    return int(
        base_seed
        + 1_000_003 * (attempt_number - 1)
        + 10_007 * (slot_index + 1)
    )


def sample_generic_candidate_batch(
    *,
    root: Path,
    output_dataset: str,
    motions: list[str],
    seed: int,
    physics_workers: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample, simulate and check one batch of generic scenes."""
    run(
        [
            sys.executable,
            "-m",
            "tools.sampling.sample_pybullet_base",
            "--output-dataset",
            output_dataset,
            "--seed",
            str(seed),
            "--motions",
            *motions,
        ],
        root,
    )
    manifest_path = root / "datasets" / output_dataset / "manifest.json"
    manifest = load_json(manifest_path)
    simulation_output_root = manifest_path.parent / "physics"
    run(
        [
            sys.executable,
            "-m",
            "tools.physics.run_pybullet_batch",
            "--manifest",
            str(manifest_path),
            "--output-root",
            str(simulation_output_root),
            "--workers",
            str(physics_workers),
            "--allow-audit-rejections",
        ],
        root,
    )
    return manifest, load_json(simulation_output_root / "manifest.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dataset", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--physics-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    matrix = load_json(MATRIX_PATH)
    dependency_paths = declared_paths(root, matrix["dependencies"])
    implementation_paths = declared_paths(root, matrix["implementation"])
    passive_fixture_pipelines = {
        str(environment["generator"])
        for environment in matrix["environments"]
        if f"{environment['generator']}_backend" in dependency_paths
    }
    registry = load_json(dependency_paths["asset_proxy_registry"])
    backend = load_json(dependency_paths["physics_backend"])
    edge_rules = backend["asset_proxy_rules"]["motion_profiles"]["edge_exit"]
    minimum_edge_fill = float(edge_rules["minimum_proxy_volume_fill_ratio"])
    edge_eligible_dynamic_ids = {
        str(record["asset_id"])
        for record in registry["records"]
        if record["proxy"]["kind"] == "dynamic_rigid"
        and record["admission"].get("sampling_enabled", False)
        and proxy_volume_fill_ratio(record) >= minimum_edge_fill
    }
    schedule = build_schedule(
        matrix,
        args.count,
        args.seed,
        profile_dynamic_eligibility={"edge_exit": edge_eligible_dynamic_ids},
    )
    dataset_root = (root / "datasets" / args.output_dataset).resolve()
    datasets_root = (root / "datasets").resolve()
    if datasets_root not in dataset_root.parents:
        raise ValueError("output dataset must remain under the project datasets directory")
    if dataset_root.exists():
        raise SystemExit(f"output exists: {dataset_root}")
    dataset_root.mkdir(parents=True)

    records: list[dict[str, Any]] = []
    generic_slots = [slot for slot in schedule if slot["generator"] == "pybullet_base"]
    if generic_slots:
        candidate_root = f"{args.output_dataset}/generic_matrix/candidates"
        initial_manifest, initial_simulation = sample_generic_candidate_batch(
            root=root,
            output_dataset=f"{candidate_root}/initial",
            motions=[str(slot["motion_intent"]) for slot in generic_slots],
            seed=args.seed,
            physics_workers=args.physics_workers,
        )
        initial_simulation_by_scene = {
            str(record["scene_id"]): record
            for record in initial_simulation["records"]
        }
        accepted_samples: list[dict[str, Any]] = []
        for slot, initial_child in zip(generic_slots, initial_manifest["samples"]):
            child = initial_child
            simulation_record = initial_simulation_by_scene[str(child["scene_id"])]
            attempt_number = 1
            while not (
                simulation_record.get("ok") and simulation_record.get("audit_passed")
            ):
                if attempt_number >= GENERIC_MAX_ATTEMPTS:
                    raise RuntimeError(
                        "generic slot exhausted its attempts: "
                        f"index={slot['index']} motion={slot['motion_intent']} "
                        f"failed_checks={simulation_record.get('failed_checks', [])}"
                    )
                attempt_number += 1
                retry_dataset = (
                    f"{candidate_root}/slot_{int(slot['index']):06d}/"
                    f"attempt_{attempt_number:02d}"
                )
                retry_manifest, retry_simulation = sample_generic_candidate_batch(
                    root=root,
                    output_dataset=retry_dataset,
                    motions=[str(slot["motion_intent"])],
                    seed=generic_retry_seed(
                        args.seed, int(slot["index"]), attempt_number
                    ),
                    physics_workers=1,
                )
                child = retry_manifest["samples"][0]
                simulation_record = retry_simulation["records"][0]
            child = copy.deepcopy(child)
            trajectory_path = Path(str(simulation_record["trajectory_path"])).resolve()
            simulation_record_path = trajectory_path.with_name(
                "simulation_record.json"
            )
            child["simulation_record_path"] = str(
                simulation_record_path.relative_to(root)
            )
            child["trajectory_path"] = str(trajectory_path.relative_to(root))
            accepted_samples.append(child)

        generic_root = dataset_root / "generic_matrix"
        child_manifest = copy.deepcopy(initial_manifest)
        child_manifest_path = generic_root / "manifest.json"
        child_manifest.update(
            {
                "dataset_id": f"{args.output_dataset}/generic_matrix",
                "samples": accepted_samples,
            }
        )
        write_json(child_manifest_path, child_manifest)
        for slot, child in zip(generic_slots, accepted_samples):
            records.append(
                {
                    **slot,
                    "pipeline": "generic_pybullet",
                    "metadata_path": child["metadata_path"],
                }
            )

    asset_records: list[dict[str, Any]] = []
    for slot in schedule:
        if slot["generator"] == "pybullet_base":
            continue
        scene_dir = dataset_root / "specialized" / slot["scene_id"]
        if slot["generator"] == "billiards":
            run(
                [
                    sys.executable,
                    "-m",
                    module_name(root, implementation_paths["billiards_generator"]),
                    "--output",
                    str(scene_dir),
                    "--profile",
                    slot["profile"],
                    "--support-id",
                    slot["support_asset_id"],
                    "--scene-id",
                    slot["scene_id"],
                    "--seed",
                    str(slot["seed"]),
                ],
                root,
            )
            metadata_path = scene_dir / "metadata.json"
            record = {
                **slot,
                "pipeline": "billiards",
                "metadata_path": str(metadata_path.relative_to(root)),
            }
            records.append(record)
            continue
        if slot["generator"] in passive_fixture_pipelines:
            pipeline = str(slot["generator"])
            run(
                [
                    sys.executable,
                    "-m",
                    module_name(root, implementation_paths[f"{pipeline}_generator"]),
                    "--output",
                    str(scene_dir),
                    "--profile",
                    slot["profile"],
                    "--scene-id",
                    slot["scene_id"],
                    "--seed",
                    str(slot["seed"]),
                ],
                root,
            )
            metadata_path = scene_dir / "metadata.json"
            record = {
                **slot,
                "pipeline": pipeline,
                "metadata_path": str(metadata_path.relative_to(root)),
            }
            records.append(record)
            continue
        asset_command = [
            sys.executable,
            "-m",
            "tools.sampling.sample_asset_proxy_scenes",
            "--output",
            str(scene_dir),
            "--seed",
            str(slot["seed"]),
            "--support-id",
            slot["support_asset_id"],
            "--dynamic-id",
            slot["dynamic_asset_id"],
            "--profile",
            slot["profile"],
            "--scene-id-prefix",
            slot["scene_id"],
        ]
        if slot["static_prop_asset_id"]:
            asset_command.extend(
                ["--static-prop-id", slot["static_prop_asset_id"]]
            )
        run(asset_command, root)
        child = load_json(scene_dir / "manifest.json")["records"][0]
        record = {
            **slot,
            "pipeline": "asset_proxy",
            "child_scene_id": child["scene_id"],
            "metadata_path": child["metadata_path"],
        }
        records.append(record)
        asset_records.append(child)

    records.sort(key=lambda record: int(record["index"]))
    if asset_records:
        write_json(
            dataset_root / "asset_proxy_manifest.json",
            {"records": asset_records},
        )
    manifest = {
        "schema_version": "scenario_one_object_decoupled_manifest",
        "dataset_id": args.output_dataset,
        "generic_manifest_path": (
            f"datasets/{args.output_dataset}/generic_matrix/manifest.json"
            if generic_slots
            else None
        ),
        "asset_proxy_manifest_path": (
            str((dataset_root / "asset_proxy_manifest.json").relative_to(root))
            if asset_records
            else None
        ),
        "records": records,
    }
    write_json(dataset_root / "manifest.json", manifest)
    print(dataset_root / "manifest.json")


if __name__ == "__main__":
    main()
