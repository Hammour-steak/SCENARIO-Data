"""Load the three-object sampling rules and derive candidate seeds."""
from __future__ import annotations
import copy
from pathlib import Path

from tools.core.hashing import sha256_json
from tools.core.json_io import read_json

ROOT = Path(__file__).resolve().parents[2]
OBJECT_IDS = ('object_a','object_b','object_c')


def candidate_seed(master_seed: int, cell_id: str, candidate_index: int, purpose: str) -> int:
    return int(sha256_json([master_seed,cell_id,candidate_index,purpose])[:16],16)


def load_sampling_rules(root: Path = ROOT, *, matrix_path: Path | None = None) -> dict:
    root=root.resolve()
    configs=root/'configs'
    matrix_path=configs/(matrix_path or 'three_object_sampling_matrix.json')
    matrix=read_json(matrix_path)
    paths={'matrix':matrix_path}
    for name,key in [('motion','motion_rules'),('scene','scene_rules')]:
        paths[name]=configs/matrix[key]
    values={key:read_json(path) for key,path in paths.items()}
    media=read_json(root/'configs/video.json')
    return {**copy.deepcopy(values),'media':media}
