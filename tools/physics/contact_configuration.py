"""Resolve the contact-processing threshold used by simulation and export."""

from __future__ import annotations

from typing import Any, Mapping


def contact_processing_threshold(scene: Mapping[str, Any]) -> float:
    adapter = scene["backend_binding"]["adapter_id"]
    value = 0.0
    if adapter in {"billiards", "billiards_two_object", "billiards_three_object"}:
        value = scene["adapter_payload"]["backend"]["billiards_rules"]["ball_dynamics"].get(
            "contact_processing_threshold_m", 0.0
        )
    return float(value)
