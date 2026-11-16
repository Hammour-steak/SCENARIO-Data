"""Camera search for three-ball pinball scenes over the whole pinfield."""
import numpy as np
import copy,json
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tools.core.rigid_geometry import quaternion_matrix_wxyz
from tools.physics.specialized_sphere_simulation import _pinball_fixture
from tools.rendering.static_fixture_rays import static_fixture_rays
from tools.rendering.three_object_camera import audit_three_objects,solve_camera_candidates,sphere_trajectory_view as trajectory_view
from tools.rendering.camera_solver import project_points


def camera_contract(metadata):
    contract = copy.deepcopy(metadata['three_object'])
    path = Path(__file__).resolve().parents[2] / 'configs/three_object_pinball_camera.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    families, lenses = config['view_families'], config['focal_length_mm']
    contract['camera_rules'].update(reference=config['reference'],
                                  view_families=copy.deepcopy(families), focal_length_mm=list(lenses))
    return contract


def fixture_framing_points(metadata):
    """Convex envelopes containing each true collider, without rotated-box AABB voids."""
    points=[]
    for c in metadata['physics']['fixture']['colliders']:
        if c['shape']=='box':
            local=np.asarray(list(product((-1.,1.),repeat=3)))*np.asarray(c['half_extents_m'])
        else:
            # A regular circumscribed 32-gon contains the whole circular section;
            # its prism therefore bounds every point of the actual cylinder.
            sides=32;angles=np.arange(sides)*2*np.pi/sides
            radius=float(c['radius_m'])/np.cos(np.pi/sides)
            local=np.asarray([[radius*np.cos(a),radius*np.sin(a),z] for z in (-c['length_m']/2,c['length_m']/2) for a in angles])
        x,y,z,w=c['orientation_quaternion_xyzw'];rotation=np.asarray(quaternion_matrix_wxyz([w,x,y,z]))
        points.append(local@rotation.T+np.asarray(c['position_m']))
    return np.concatenate(points)


@contextmanager
def pinball_fixture_rays(root,metadata):
    scene={'adapter_payload':{'fixture':metadata['physics']['fixture']}}
    with static_fixture_rays(lambda pb:_pinball_fixture(pb,scene,root)[0]) as (blocked,_):
        yield blocked,fixture_framing_points(metadata)


def audit_pinball_camera(metadata,arrays,camera,*,static_occlusion,fixture_points):
    contract=camera_contract(metadata);rules=contract['camera_rules']
    points=np.asarray(fixture_points)
    audit=audit_three_objects(metadata,trajectory_view(metadata,arrays),camera,contract=contract,
        resolution=metadata['render']['resolution'],blockers=[],static_occlusion=static_occlusion)
    w,h=metadata['render']['resolution'];margin=rules['frame_margin_fraction']
    uv=project_points(points,np.asarray(camera['position_m']),np.asarray(camera['target_m']),camera['focal_length_mm'],camera['sensor_width_mm'],w/h)
    visible=bool(np.all((uv[:,:2]>=margin)&(uv[:,:2]<=1-margin)) and np.all((uv[:,2]>camera['clip_start_m'])&(uv[:,2]<camera['clip_end_m'])))
    audit['fixture_framing']={'passed':visible,'point_count':len(points)}
    audit['passed']=bool(audit['passed'] and visible)
    return audit


def solve_pinball_camera(root,metadata,arrays):
    contract=camera_contract(metadata)
    with pinball_fixture_rays(root,metadata) as (blocked,points):
        camera=solve_camera_candidates(metadata,trajectory_view(metadata,arrays),contract=contract,
            resolution=metadata['render']['resolution'],inclined=False,framing_points=points,
            audit_fn=lambda m,_,c:audit_pinball_camera(m,arrays,c,static_occlusion=blocked,fixture_points=points))
    camera.update(solver_version='three_object_pinball_camera',structure_context='passive_pinball_full_fixture')
    return camera
