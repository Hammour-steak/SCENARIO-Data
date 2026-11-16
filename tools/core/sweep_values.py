"""Object-count-neutral one-factor sweep value construction."""

from __future__ import annotations

import math
from typing import Any


SWEEP_AXES = ("mass_kg", "contact_friction", "contact_restitution")
SWEEP_LEVEL_COUNT = 5
SWEEP_BASE_LEVEL_INDEX = SWEEP_LEVEL_COUNT // 2
SWEEP_DERIVED_LEVELS = tuple(
    index for index in range(SWEEP_LEVEL_COUNT) if index != SWEEP_BASE_LEVEL_INDEX
)
SWEEP_VARIANTS_PER_TARGET = len(SWEEP_AXES) * len(SWEEP_DERIVED_LEVELS)


def sweep_target_indices(
    object_count: int, indices: list[int] | tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Return declared sweep targets; omitted selection targets every dynamic object."""
    return tuple(range(object_count)) if indices is None else tuple(indices)


def round_sweep_value(value: float) -> float:
    """Round a sweep value using the published metadata precision."""

    return round(float(value), 6)


def counterfactual_mass_values(base_value: float, multipliers: list[float]) -> list[float]:
    """Scale the base mass by each multiplier."""
    values = [round_sweep_value(base_value * multiplier) for multiplier in multipliers]
    if any(not math.isfinite(v) or v <= 0.0 for v in values) or any(
        a >= b for a, b in zip(values, values[1:])
    ):
        raise ValueError("mass intervention values must remain positive, finite and distinct after rounding")
    return values


def allowed_sweep_domain(
    base_value: float,
    axis_rules: dict[str, Any],
    mass_bounds: list[float] | None,
    axis: str,
    domain_override: list[float] | None,
) -> list[float]:
    if axis == "mass_kg":
        if axis_rules.get("domain_policy") == "counterfactual_relative_mass":
            values = counterfactual_mass_values(base_value, axis_rules["level_multipliers"])
            return [values[0], values[-1]]
        if mass_bounds is None:
            return [base_value * 0.5, base_value * 2.0]
        return [float(mass_bounds[0]), float(mass_bounds[1])]
    if domain_override is not None:
        return [float(domain_override[0]), float(domain_override[1])]
    return [float(value) for value in axis_rules["domain"]]


def resolve_sweep_domain(
    base_value: float,
    axis_rules: dict[str, Any],
    allowed_domain: list[float],
) -> list[float]:
    allowed_low, allowed_high = allowed_domain
    policy = axis_rules.get("range_policy", {})
    mode = str(policy.get("mode", "global"))
    if mode == "relative_multipliers":
        low = max(allowed_low, base_value * float(policy["lower_multiplier"]))
        high = min(allowed_high, base_value * float(policy["upper_multiplier"]))
    elif mode == "linear_symmetric_span":
        span = max(
            float(policy["minimum_absolute_span"]),
            abs(base_value) * float(policy["relative_span"]),
        )
        low = max(allowed_low, base_value - span)
        high = min(allowed_high, base_value + span)
    elif mode == "global":
        low, high = allowed_low, allowed_high

    if low < high and low <= base_value <= high:
        return [low, high]
    return [allowed_low, allowed_high]


def sweep_values(
    base_value: float,
    axis_rules: dict[str, Any],
    mass_bounds: list[float] | None,
    axis: str,
    domain_override: list[float] | None = None,
    endpoint_policy: dict[str, Any] | None = None,
) -> list[float]:
    if axis == "mass_kg" and axis_rules.get("domain_policy") == "counterfactual_relative_mass":
        return counterfactual_mass_values(base_value, axis_rules["level_multipliers"])
    allowed_domain = allowed_sweep_domain(
        base_value,
        axis_rules,
        mass_bounds,
        axis,
        domain_override,
    )
    low, high = resolve_sweep_domain(base_value, axis_rules, allowed_domain)
    if not (math.isfinite(base_value) and low < high):
        raise ValueError(f"invalid sweep domain for {axis}: {low}, {high}")
    if not (low <= base_value <= high):
        raise ValueError(
            f"base value {base_value} is outside the declared {axis} domain "
            f"[{low}, {high}]"
        )

    endpoint_policy = endpoint_policy or {}
    fixed_positions = [
        float(value)
        for value in endpoint_policy.get(
            "normalized_positions", axis_rules["level_positions"]
        )
    ]
    expected_count = int(endpoint_policy.get("level_count", axis_rules["level_count"]))
    scale = axis_rules["scale"]

    def interpolate(start: float, end: float, fraction: float) -> float:
        if scale == "log":
            return start * math.exp(fraction * math.log(end / start))
        return start + fraction * (end - start)

    base_policy = endpoint_policy.get(
        "base_value_policy", "preserve_exactly_at_nearest_position"
    )
    middle_policy = base_policy == "preserve_exactly_at_middle_position"
    middle_index = expected_count // 2
    is_interior_base = low < base_value < high

    if middle_policy and expected_count % 2 == 1 and is_interior_base:
        values = []
        for index, position in enumerate(fixed_positions):
            if index <= middle_index:
                fraction = position / fixed_positions[middle_index]
                value = interpolate(low, base_value, fraction)
            else:
                fraction = (
                    position - fixed_positions[middle_index]
                ) / (fixed_positions[-1] - fixed_positions[middle_index])
                value = interpolate(base_value, high, fraction)
            values.append(round_sweep_value(value))
        values[middle_index] = round_sweep_value(base_value)
    else:
        if middle_policy and not is_interior_base:
            edge_policy = endpoint_policy.get("edge_policy")
            raise ValueError(
                f"{axis} base cannot occupy the middle level under edge policy "
                f"{edge_policy!r}; widen the declared domain or reject this base"
            )

        if scale == "log":
            base_position = math.log(base_value / low) / math.log(high / low)
        else:
            base_position = (base_value - low) / (high - low)
        base_position = min(1.0, max(0.0, base_position))
        nearest = min(
            range(len(fixed_positions)),
            key=lambda index: abs(fixed_positions[index] - base_position),
        )
        fixed_positions[nearest] = base_position
        positions = sorted(fixed_positions)
        values = [
            round_sweep_value(interpolate(low, high, position))
            for position in positions
        ]
        closest = min(
            range(len(values)), key=lambda index: abs(values[index] - base_value)
        )
        values[closest] = round_sweep_value(base_value)
    if len(set(values)) != len(values):
        raise ValueError(f"{axis} domain is too narrow for five distinct levels")
    if any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError(f"{axis} values are not strictly ordered after rounding")
    return values
