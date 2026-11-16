"""Pure resolution of nominal and effective integration time grids."""
from __future__ import annotations
from typing import Any, Mapping


def generic_integration_configuration(source: Mapping[str, Any]) -> dict[str, Any]:
    simulation = source["simulation"]
    time = simulation["time"]
    nominal = time["simulation_hz"]
    fps = time["output_fps"]
    exact = simulation.get("support", {}).get("exact_static_binding")
    ballistic = any(obj.get("expected_motion", {}).get("contact_mode") == "ballistic_then_contact"
                    for obj in simulation["objects"])
    factor = 2 if exact is not None and ballistic else 1
    actual = nominal * factor
    return {"nominal_simulation_hz": nominal, "substep_factor": factor,
            "simulation_hz": actual, "steps_per_frame": actual // fps,
            "fixed_time_step_s": 1.0 / actual}
