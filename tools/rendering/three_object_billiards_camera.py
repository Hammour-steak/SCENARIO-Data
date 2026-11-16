"""Camera search for three-ball billiards scenes."""
import numpy as np
from contextlib import contextmanager
from tools.assets.static_support_proxy import create_pybullet_static_support
from tools.rendering.three_object_camera import audit_three_objects, solve_camera_candidates, sphere_trajectory_view as trajectory_view
from tools.rendering.static_fixture_rays import exact_static_support_rays

@contextmanager
def static_support_rays(root,binding):
    """Exact static-mesh rays against the billiards table."""
    with exact_static_support_rays(
        root,binding,create_support=create_pybullet_static_support
    ) as blocked:
        yield blocked


def audit_billiards_camera(metadata,arrays,camera,*,static_occlusion):
    contract=metadata['three_object']
    audit=audit_three_objects(metadata,trajectory_view(metadata,arrays),camera,contract=contract,
        resolution=metadata['render']['resolution'],blockers=[],static_occlusion=static_occlusion)
    return audit


def solve_billiards_camera(root,metadata,arrays):
    contract=metadata['three_object']
    heading=contract['initial_parameters']['heading']
    with static_support_rays(root,metadata['physics']['static_support_binding']) as blocked:
        def audit_fn(m,_,camera):return audit_billiards_camera(m,arrays,camera,static_occlusion=blocked)
        camera=solve_camera_candidates(metadata,trajectory_view(metadata,arrays),contract=contract,
            resolution=metadata['render']['resolution'],inclined=False,audit_fn=audit_fn,
            direction_rotation=np.diag([heading,heading,1.]))
    camera.update(solver_version='three_object_billiards_camera',structure_context='billiards_table')
    return camera
