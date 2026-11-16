"""Validate the 180-case benchmark selection and a downloaded release."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

CASE_COUNT = 180
BASE_COUNT = 60
ROLES = ("base", "low", "high")
PARAMETER_COUNTS = {"mass_kg": 22, "contact_friction": 19, "contact_restitution": 19}
SEED = 20261008


def validate_selection(data):
    entries = data["entries"]
    if data.get("seed") != SEED:
        raise ValueError("Unsupported benchmark seed")
    if data.get("sample_count") != CASE_COUNT or len(entries) != CASE_COUNT:
        raise ValueError("The benchmark has 180 cases")
    for key in ("case_id", "sample_id"):
        if len({e[key] for e in entries}) != CASE_COUNT:
            raise ValueError("Duplicate " + key)
    groups = defaultdict(dict)
    for index, entry in enumerate(entries):
        slot, role = index // 3 + 1, ROLES[index % 3]
        n = (slot - 1) // 20 + 1
        if (entry["slot"] != slot or entry["role"] != role or entry["object_count"] != n
                or entry["case_id"] != f"{slot:03d}_{n}obj_{role}"):
            raise ValueError("Case order differs")
        if entry["variant"] != ("base" if role == "base" else "sweep"):
            raise ValueError("Variant and role disagree")
        if entry["split"] != "test" or entry["seed"] != SEED:
            raise ValueError("Split or seed mismatch")
        ids = entry["object_ids"]
        if len(ids) != n or len(set(ids)) != n or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("Invalid object identities")
        if entry["target_object_id"] not in ids:
            raise ValueError("Parameter target is not a scene object")
        parameter, value = entry["parameter"], entry["value"]
        if parameter not in PARAMETER_COUNTS:
            raise ValueError("Unsupported physical parameter")
        if (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
                or value < 0 or (parameter == "mass_kg" and value <= 0)):
            raise ValueError("Invalid physical value")
        groups[slot][role] = entry
    if len(groups) != BASE_COUNT:
        raise ValueError("Expected 60 groups")
    parameters = Counter()
    for group in groups.values():
        if set(group) != set(ROLES):
            raise ValueError("Missing base or sweep video")
        base = group["base"]
        parameters[base["parameter"]] += 1
        if not group["low"]["value"] < base["value"] < group["high"]["value"]:
            raise ValueError("Expected low < base < high")
        if not base["sample_id"].endswith("__base"):
            raise ValueError("Base sample ID must end with __base")
        prefix = base["sample_id"].removesuffix("__base")
        for role, entry in group.items():
            for key in ("base_scene_id", "parameter", "target_object_id", "object_ids", "object_count"):
                if entry[key] != base[key]:
                    raise ValueError("Sweep video changes " + key)
            if role != "base":
                level = "00" if role == "low" else "04"
                expected = f"{prefix}__sweep_{base['target_object_id']}_{base['parameter']}_{level}"
                if entry["sample_id"] != expected:
                    raise ValueError("Sweep sample does not match its base")
    if parameters != Counter(PARAMETER_COUNTS):
        raise ValueError("Incorrect parameter distribution")
    return {"benchmark": data["benchmark"], "cases": CASE_COUNT, "groups": BASE_COUNT,
            "parameters": dict(parameters)}


def groups_from_selection(data):
    """Sweep groups for scoring, in benchmark order."""
    validate_selection(data)
    result = []
    for index in range(0, len(data["entries"]), 3):
        base, *levels = data["entries"][index:index + 3]
        condition = lambda e: {"case_id": e["case_id"], "value": e["value"]}
        result.append(dict(base_id=str(base["slot"]), parameter=base["parameter"],
                           target_object_id=base["target_object_id"], object_ids=base["object_ids"],
                           base=condition(base), levels=[condition(e) for e in levels]))
    return result


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_release(root, selection_path=None):
    """Check a downloaded benchmark against this repository's selection."""
    root = Path(root).resolve()
    canonical = Path(selection_path) if selection_path else Path(__file__).with_name("selection.json")
    expected = digest(canonical)

    def confined(relative):
        if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
            raise ValueError("Invalid release path")
        value = Path(relative)
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("Release path escapes root")
        path = root / value
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError("Missing release file: " + relative)
        return path

    if digest(confined("selection.json")) != expected:
        raise ValueError("Release selection differs from this repository")
    selection = json.loads(canonical.read_text())
    result = validate_selection(selection)
    release = json.loads(confined("manifest.json").read_text())
    if release.get("sample_count") != CASE_COUNT or release.get("selection_sha256") != expected:
        raise ValueError("Release manifest does not match the selection")
    if digest(confined("checksums.json")) != release.get("checksums_sha256"):
        raise ValueError("Checksum list changed")
    hashes = {}
    for item in json.loads(confined("checksums.json").read_text())["files"]:
        rel = item["path"]
        if rel in hashes:
            raise ValueError("Duplicate release file")
        path = confined(rel)
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError("Release file changed: " + rel)
        hashes[rel] = item["sha256"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and ".cache" not in p.relative_to(root).parts}
    if actual != set(hashes) | {"manifest.json", "checksums.json"}:
        raise ValueError("Missing or unlisted release files")
    if hashes.get("controls/manifest.json") != release.get("controls_sha256"):
        raise ValueError("Control manifest changed")
    controls = json.loads(confined("controls/manifest.json").read_text())
    published = {e["case_id"]: e for e in release["entries"]}
    control_rows = {e["case_id"]: e for e in controls["entries"]}
    ids = {e["case_id"] for e in selection["entries"]}
    if set(published) != ids or set(control_rows) != ids:
        raise ValueError("Release cases differ from the selection")
    keys = ("case_id", "sample_id", "base_scene_id", "object_count", "object_ids", "slot", "role",
            "variant", "parameter", "value", "target_object_id", "split", "seed")
    for entry in selection["entries"]:
        cid = entry["case_id"]
        rel = published[cid]["sample"]
        if rel not in hashes:
            raise ValueError("Unchecked sample file")
        sample = json.loads(confined(rel).read_text())
        if any(sample.get(k) != entry[k] for k in keys):
            raise ValueError("Sample differs from the selection: " + cid)
        for key, path in sample["paths"].items():
            if hashes.get(path) != sample["hashes"][key]:
                raise ValueError("Sample file differs: " + cid)
        if f"sweep/gt/{cid}.npz" not in hashes:
            raise ValueError("Missing sweep reference: " + cid)
        row = control_rows[cid]
        if row["sample_id"] != entry["sample_id"]:
            raise ValueError("Control sample differs")
        if set(row["methods"]) != {"das", "vace_trajectory", "vace_depth"}:
            raise ValueError("Missing controls")
        for method in row["methods"].values():
            for item in method["files"].values():
                if hashes.get("controls/" + item["path"]) != item["sha256"]:
                    raise ValueError("Control file differs")
    return dict(result, files=len(actual))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("selection.json"))
    parser.add_argument("--release", type=Path, help="downloaded benchmark directory")
    args = parser.parse_args()
    if args.release:
        result = validate_release(args.release, args.selection)
    else:
        result = validate_selection(json.loads(args.selection.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2))
