"""Read SCENARIO schema values from JSON strings or NumPy scalar fields."""


def schema_value(value):
    if getattr(value, "shape", None) == () and hasattr(value, "item"):
        return value.item()
    return value
