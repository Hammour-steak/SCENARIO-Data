"""Construct the initial states of generic three-object scenes."""
from __future__ import annotations
import copy
import numpy as np

from tools.core.primitive_support import initial_bounds, initial_extents

ROLES=('P','Q','R')


def center_layout_envelope(xy: dict[str,np.ndarray],extents: dict[str,np.ndarray],edge_factor: float):
    """Rigidly center the declared XY clearance envelope around the host origin."""
    low=np.min(np.asarray([xy[role]-edge_factor*extents[role][:2] for role in ROLES]),axis=0)
    high=np.max(np.asarray([xy[role]+edge_factor*extents[role][:2] for role in ROLES]),axis=0)
    offset=(low+high)/2
    return {role:value-offset for role,value in xy.items()},offset


def apply_motion(scene: dict, rules: dict, *, role_order: list[str], speed_m_s: float,
                 spacing_ratio: float, template_id: str, offset_ratio: float=0.6,
                 motion_axis: str='world_x',layout_variant: str='axis_aligned') -> dict:
    template={t['id']:t for t in rules['motion']['templates']}[template_id]
    initial=rules['motion']['initial_state']
    objects=scene['simulation']['objects']
    by_role=dict(zip(role_order,objects))
    mass=[o['material']['mass_kg'] for o in objects]
    if min(mass)<=0 or max(mass)/min(mass)>initial['maximum_role_mass_ratio']:raise ValueError('role mass ratio out of range')
    relative_bounds={r:initial_bounds(by_role[r]) for r in ROLES}
    extents={r:initial_extents(by_role[r]) for r in ROLES}
    longitudinal_axis=0 if motion_axis=='world_x' else 1
    lateral_axis=1-longitudinal_axis
    longitudinal_extent={r:float(extents[r][longitudinal_axis]) for r in ROLES}
    lateral_extent={r:float(extents[r][lateral_axis]) for r in ROLES}
    radius={r:float(extents[r][0]) for r in ROLES}
    x={'P':-spacing_ratio*(longitudinal_extent['P']+longitudinal_extent['Q']),'Q':0.0,
       'R':spacing_ratio*(longitudinal_extent['Q']+longitudinal_extent['R'])}
    xy={role:np.array([value,0.]) for role,value in x.items()}
    velocities={r:np.array([speed_m_s if r=='P' else 0.,0.,0.]) for r in ROLES}
    parameters={'speed_m_s':speed_m_s,'spacing_ratio':spacing_ratio}
    if layout_variant!='axis_aligned':parameters['layout_variant']=layout_variant
    if template_id=='chain_transfer' and layout_variant.startswith('angled_chain_'):
        sign=1. if layout_variant.endswith('_left') else -1.
        pair_radius=radius['P']+radius['Q']
        vertical_normal=(radius['Q']-radius['P'])/pair_radius
        horizontal_square=1-offset_ratio**2-vertical_normal**2
        if horizontal_square<=0:raise ValueError('offset and unequal radii leave no first contact')
        normal=np.array([np.sqrt(horizontal_square),sign*offset_ratio])
        xy['Q'][1]=sign*offset_ratio*pair_radius
        xy['R']=xy['Q']+spacing_ratio*(radius['Q']+radius['R'])*normal
        parameters.update(offset_ratio=offset_ratio,turn_side='left' if sign>0 else 'right',
                          predicted_Q_direction_after_first_contact=normal.tolist())
    if template_id=='successive_hits':
        pair_radius=radius['P']+radius['Q']
        sign=-1. if layout_variant=='offset_successive_right' else 1.
        xy['Q'][1]=sign*offset_ratio*pair_radius
        vertical_normal=(radius['Q']-radius['P'])/pair_radius
        horizontal_square=1-offset_ratio**2-vertical_normal**2
        if horizontal_square<=0:raise ValueError('offset and unequal radii leave no first contact')
        normal=np.array([np.sqrt(horizontal_square),sign*offset_ratio])
        first_position=np.array([-pair_radius*normal[0],0.])
        restitution=by_role['P']['material']['contact_restitution']*by_role['Q']['material']['contact_restitution']
        coefficient=(1+restitution)*by_role['Q']['material']['mass_kg']/(by_role['P']['material']['mass_kg']+by_role['Q']['material']['mass_kg'])
        outgoing=np.array([1.,0.])-coefficient*normal[0]*normal
        if outgoing[0]<=0 or np.linalg.norm(outgoing)<.05:raise ValueError('first collision estimate leaves no forward continuation')
        outgoing/=np.linalg.norm(outgoing)
        xy['R']=first_position+spacing_ratio*(radius['P']+radius['R'])*outgoing
        parameters.update(offset_ratio=offset_ratio,placement_estimator='isolated_smooth_sphere_normal_impulse',
                          turn_side='left' if sign>0 else 'right',
                          predicted_P_direction_after_first_contact=outgoing.tolist())
    elif template_id=='converging_hits':
        right_spacing=min(initial['separation_in_pair_diameters'][1],1.5*spacing_ratio)
        xy['R'][0]=right_spacing*(radius['Q']+radius['R'])
        right_speed=max(initial['initial_speed_m_s'][0],.65*speed_m_s)
        velocities['R']=np.array([-right_speed,0.,0.])
        parameters.update(R_speed_m_s=right_speed,R_spacing_ratio=right_spacing)
    elif template_id=='pair_control':
        lane=spacing_ratio*(lateral_extent['R']+max(lateral_extent['P'],lateral_extent['Q']))
        sign=-1. if layout_variant=='crossing_control_right' else 1.
        crossing_x=(xy['P'][0]-1.1*(longitudinal_extent['P']+longitudinal_extent['R'])
                    if layout_variant.startswith('crossing_control_') else xy['P'][0])
        xy['R']=np.array([crossing_x,sign*lane])
        if layout_variant.startswith('crossing_control_'):
            if by_role['R']['geometry']['type']=='sphere':
                cross_speed=max(initial['initial_speed_m_s'][0],.75*speed_m_s)
            else:
                cross_speed=float(initial['crossing_primitive_speed_m_s'])
            velocities['R']=np.array([0.,-sign*cross_speed,0.])
            parameters.update(R_speed_m_s=cross_speed,crossing_lane_separation_m=float(sign*lane),
                              crossing_longitudinal_position_m=float(crossing_x),
                              crossing_trailing_clearance_ratio=1.1,
                              crossing_speed_ratio=float(cross_speed/speed_m_s),
                              crossing_side='left' if sign>0 else 'right')
        else:
            velocities['R']=np.array([speed_m_s,0.,0.])
            parameters.update(R_speed_m_s=speed_m_s,parallel_lane_separation_m=float(xy['R'][1]))
    support=scene['simulation']['support'];bounds=support['safe_surface_bounds']
    inclined=support.get('support_shape')=='inclined_ramp'
    if inclined:
        from tools.core.inclined_support import inclined_frame,supported_sphere_state
        material_policy=initial.get('inclined_material_policy')
        if material_policy is not None:
            source_values={}
            for role,obj in by_role.items():
                material=obj['material']
                source_values[role]={
                    'contact_friction':float(material['contact_friction']),
                    'rolling_friction':float(material['rolling_friction']),
                }
                material['contact_friction']=max(
                    float(material_policy['contact_friction_minimum']),
                    float(material['contact_friction']))
                material['rolling_friction']=float(material_policy['rolling_friction'])
            parameters['inclined_material_policy']={
                **copy.deepcopy(material_policy),
                'source_values_by_role':source_values,
            }
        frame=inclined_frame(support)
        if 'independent_lane_lead_in_pair_radii' in initial:
            lead_ratio=float(initial['independent_lane_lead_in_pair_radii'])
            lead=lead_ratio*(radius['Q']+radius['R'])
            xy['R'][0]=xy['Q'][0]+lead
            parameters.update(R_lead_in_Q_R_radii=lead_ratio,R_lead_from_Q_m=lead)
    rotation=(np.eye(2) if motion_axis=='world_x' else np.array([[0.,-1.],[1.,0.]]))
    xy={role:rotation@value for role,value in xy.items()}
    velocities={role:np.concatenate([rotation@value[:2],value[2:]]) for role,value in velocities.items()}
    if support.get('exact_static_binding') is not None:
        xy,centering_offset=center_layout_envelope(
            xy,extents,float(rules['scene']['layout']['edge_clearance_in_object_radii']))
        parameters['exact_mesh_layout_centering_offset_xy_m']=centering_offset.tolist()
    approach=rotation@np.array([1.,0.])
    center=[float(np.mean(bounds[a])) for a in ('x','y')]
    for role,obj in by_role.items():
        state=copy.deepcopy(obj['initial_state'])
        state.update(position_m=[center[0]+xy[role][0],center[1]+xy[role][1],support['surface_center_z_m']-relative_bounds[role][0][2]],
                     contact_point_m=[center[0]+xy[role][0],center[1]+xy[role][1],support['surface_center_z_m']],
                     linear_velocity_m_s=velocities[role].tolist(),
                     angular_velocity_rad_s=copy.deepcopy(initial['angular_velocity_rad_s']))
        if inclined:
            position,contact=supported_sphere_state(frame,state['position_m'][:2],radius[role])
            state.update(position_m=position.tolist(),contact_point_m=contact.tolist())
        obj['initial_state']=state
        obj['expected_motion']={'motion_family':'three_object_'+template_id,'contact_mode':'supported',
                                'must_remain_finite':True,'initial_motion_mode':initial['motion_mode'] if role in template['initially_moving_roles'] else 'rest'}
    contract={'schema_version':'scenario_three_object_motion_contract','template':copy.deepcopy(template),
        'roles':{r:by_role[r]['object_id'] for r in ROLES},'thresholds':copy.deepcopy(rules['motion']['thresholds']),
        'approach_direction_world':[float(approach[0]),float(approach[1]),0.0],
        'initial_parameters':parameters,
        'camera_rules':copy.deepcopy(rules['scene']['camera'])}
    if motion_axis!='world_x':contract['layout_axis']=motion_axis
    if layout_variant!='axis_aligned':contract['layout_variant']=layout_variant
    scene['three_object']=contract
    dimensions=scene['semantic_sampling']['five_dimensions']
    dimensions['motion']={'family':'three_object_'+template_id,'subtype':template_id,
                          'direction':'positive_world_x_reference' if motion_axis=='world_x' else 'positive_world_y_reference'}
    if layout_variant!='axis_aligned':dimensions['motion']['layout_variant']=layout_variant
    dimensions['camera_observation']={'observation_intent':'three_object_events','structure_context':'horizontal_surface'}
    if inclined:dimensions['camera_observation']['structure_context']='inclined_surface'
    return scene
