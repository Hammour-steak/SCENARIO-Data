"""Rebuild the table binding of a billiards template scene from the proxy catalog."""
from pathlib import Path
import copy
from tools.assets.physical_proxy_catalog import load_catalog, records_by_id
from tools.assets.static_support_proxy import compile_static_support_binding


def refresh_billiards_fixture(root: Path, template: dict) -> dict:
    billiards = copy.deepcopy(template)
    catalog_path = root / billiards["physical_proxy_catalog"]["path"]
    _, records = load_catalog(root, catalog_path)
    old = billiards["physics"]["static_support_binding"]
    record = records_by_id(records)[old["asset_id"]]
    frame = old["target_support_frame"]
    current = compile_static_support_binding(
        record, usage_id=old["usage_id"],
        target_size_xy_m=frame["size_xy_m"],
        target_center_xy_m=frame["center_xy_m"],
        target_support_plane_z_m=frame["plane_z_m"],
        maximum_axis_scale_ratio=old["usage_contract"]["maximum_axis_scale_ratio"],
    )
    billiards["physics"]["static_support_binding"] = current
    billiards["physical_proxy_catalog"] = {
        "path": catalog_path.resolve().relative_to(root.resolve()).as_posix(),
    }
    return billiards
