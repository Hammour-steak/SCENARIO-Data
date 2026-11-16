"""Derive the base sample and twelve sweep variants of a three-object scene."""
from tools.sampling.derive_physics_sweep import derive_one,normalize_canonical_base


def derive_group(candidate,candidate_path,root,config,config_path,profiles,registry):
    members=[]
    for axis in config['axes']:
        for level in range(5):
            if level==2 and axis!='mass_kg':continue
            member=derive_one(candidate,candidate_path,root,config,config_path,axis,level,profiles,registry,target_object_index=0)
            members.append(normalize_canonical_base(member) if level==2 else member)
    return members
