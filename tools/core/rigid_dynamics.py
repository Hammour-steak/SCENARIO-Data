"""Analytic primitive rigid-body inertia in the body frame."""
from __future__ import annotations
import numpy as np


def principal_inertia(shape: str, size_m: np.ndarray, mass_kg: float) -> np.ndarray:
    x, y, z = np.asarray(size_m, dtype=np.float64)
    if shape == "sphere":
        value = 0.4 * mass_kg * (x / 2.0) ** 2
        return np.repeat(value, 3)
    if shape == "cylinder":
        radius = max(x, y) / 2.0
        transverse = mass_kg * (3.0 * radius * radius + z * z) / 12.0
        return np.asarray([transverse, transverse, 0.5 * mass_kg * radius * radius])
    return mass_kg * np.asarray([y * y + z * z, x * x + z * z, x * x + y * y]) / 12.0


def expected_object_inertia(record: dict) -> np.ndarray:
    """Return the inertia of a primitive or a mass-scaled compound reference."""
    mass = float(record["material"]["mass_kg"])
    profile = record.get("collision_profile", {})
    if profile.get("type") != "compound":
        geometry = record.get("geometry", {})
        return principal_inertia(
            str(geometry.get("type", "")),
            np.asarray(geometry.get("size_m"), dtype=np.float64),
            mass,
        )
    reference = profile["inertia_reference"]
    reference_mass = float(reference["reference_mass_kg"])
    diagonal = np.asarray(reference["diagonal_kg_m2"], dtype=np.float64)
    return diagonal * (mass / reference_mass)
