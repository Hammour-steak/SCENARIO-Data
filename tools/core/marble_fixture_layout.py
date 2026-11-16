"""Explicit geometric transformations of a passive marble fixture."""
import copy


def construct_marble_fixture(source_fixture,layout):
    source=copy.deepcopy(source_fixture);meshes=source['mesh_components'];boxes=source['analytic_colliders']
    translation=layout['catch_translation_m']
    source['mesh_components']=meshes[:3]
    for box in boxes:
        if box['id']!='safety_floor':box['position_m']=[float(a)+float(b) for a,b in zip(box['position_m'],translation)]
    return source
