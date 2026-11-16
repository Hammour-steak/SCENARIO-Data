"""Solver settings shared by simulation and the released metadata."""

from __future__ import annotations

from typing import Any, Mapping


TWO_OBJECT_ADAPTERS = frozenset({
    "billiards_two_object", "passive_pinball_two_object",
    "marble_run_two_object",
})
SPECIALIZED_SPHERE_ADAPTERS = TWO_OBJECT_ADAPTERS | {
    'billiards_three_object', 'passive_pinball_three_object',
    'marble_run_three_object',
}
SOLVER_ARGUMENTS = {
    "solver_iterations": "numSolverIterations",
    "deterministic_overlapping_pairs": "deterministicOverlappingPairs",
    "restitution_velocity_threshold_m_s": "restitutionVelocityThreshold",
    "enable_cone_friction": "enableConeFriction",
    "use_split_impulse": "useSplitImpulse",
    "contact_breaking_threshold_m": "contactBreakingThreshold",
    "solver_residual_threshold": "solverResidualThreshold",
}
BOOLEAN_FIELDS = frozenset({
    "deterministic_overlapping_pairs", "enable_cone_friction", "use_split_impulse",
})


def normalize_solver(values: Mapping[str, Any], *, generic: bool = False) -> dict[str, Any]:
    values = dict(values)
    if "iterations" in values:
        values["solver_iterations"] = values.pop("iterations")
    values.setdefault("deterministic_overlapping_pairs", True)
    if generic:
        values.setdefault("enable_cone_friction", True)
        values.setdefault("use_split_impulse", True)
        # The generic solver runs every iteration without an early exit.
        values.setdefault("solver_residual_threshold", 0.0)
    result = {key: values[key] for key in SOLVER_ARGUMENTS if key in values}
    for key in ("restitution_velocity_threshold_m_s", "contact_breaking_threshold_m", "solver_residual_threshold"):
        if key in result:
            result[key] = float(result[key])
    return result


def resolved_solver_configuration(
    adapter_id: str, source: Mapping[str, Any], scene: Mapping[str, Any],
) -> dict[str, Any]:
    if adapter_id == "generic_rigid":
        return normalize_solver(source["simulation"]["solver"], generic=True)
    if adapter_id in {"billiards_two_object", "billiards_three_object"}:
        return normalize_solver(scene["adapter_payload"]["backend"]["billiards_rules"]["engine"])
    return normalize_solver(source["physics"]["engine"])


def solver_arguments(configuration: Mapping[str, Any]) -> dict[str, Any]:
    return {
        argument: int(configuration[key]) if key in BOOLEAN_FIELDS else configuration[key]
        for key, argument in SOLVER_ARGUMENTS.items() if key in configuration
    }


def apply_solver_configuration(
    pb: Any, configuration: Mapping[str, Any],
) -> dict[str, Any]:
    parameters = solver_arguments(configuration)
    pb.setPhysicsEngineParameter(**parameters)
    return {"pybullet_arguments": parameters}
