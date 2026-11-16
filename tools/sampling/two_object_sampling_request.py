"""Family quotas and initial-state variation of two-object bases."""
from __future__ import annotations

import copy
from itertools import product

from tools.core.hashing import sha256_json


def profile_quotas(family: dict, count: int) -> dict[str, int]:
    ids = sorted(str(profile['id']) for profile in family['profiles'])
    quotient, remainder = divmod(count, len(ids))
    return {profile_id: quotient + (index < remainder) for index, profile_id in enumerate(ids)}


def effective_matrix(matrix: dict, request: dict) -> dict:
    result = copy.deepcopy(matrix)
    coverage = result['coverage_plan']
    settings = request['generic_coverage']
    coverage['replicates_per_cell'] = settings['replicates_per_cell']
    coverage['seed'] = settings['seed']
    for key in ('maximum_object_source_reuse', 'maximum_host_source_reuse'):
        coverage['selection_policy'][key] = settings[key]
    return result


def varied_profiles(family: dict, count: int, variation: dict, seed: int):
    """Return balanced profiles with declared spacing and speed changes."""
    quotas = profile_quotas(family, count)
    position_key, velocity_key = {
        'billiards': ('position_xy_m', 'linear_velocity_xy_m_s'),
        'passive_pinball': ('local_position_m', 'local_velocity_m_s'),
        'marble_run': ('initial_track_offset_m', 'track_velocity_m_s'),
    }[family['id']]
    grid = list(product(variation['separation_scales'], variation['speed_scales']))
    for profile in sorted(family['profiles'], key=lambda item: item['id']):
        ranked = sorted(grid, key=lambda values: (
            values != (1.0, 1.0),
            sha256_json([seed, family['id'], profile['id'], *values]),
        ))
        for index, (separation, speed) in enumerate(ranked[:quotas[profile['id']]]):
            resolved = copy.deepcopy(profile)
            scalar = family['id'] == 'marble_run'
            positions = [obj[position_key] for obj in profile['objects']]
            positions = [[value] for value in positions] if scalar else positions
            center = [(a+b)/2 for a,b in zip(*positions)]
            for obj, position in zip(resolved['objects'], positions):
                adjusted = [round(mid+(value-mid)*separation, 12) for value,mid in zip(position,center)]
                obj[position_key] = adjusted[0] if scalar else adjusted
                velocity = obj[velocity_key]
                obj[velocity_key] = round(velocity*speed, 12) if scalar else [round(value*speed, 12) for value in velocity]
            state_sha = sha256_json(resolved['objects'])
            identity = {
                'schema_version': 'scenario_specialized_initial_state_variation',
                'profile_id': profile['id'], 'variant_index': index,
                'separation_scale': float(separation), 'speed_scale': float(speed),
                'initial_profile_sha256': state_sha,
            }
            yield resolved, identity
