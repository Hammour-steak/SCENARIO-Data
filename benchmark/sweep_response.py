"""Sweep score: compare generated and ground-truth responses to a parameter change."""
from __future__ import annotations
import numpy as np


def score_group(gt, predicted, *, min_support=1, response_floor_px=1.0, predicted_visibility=None):
    """Score one sweep group.

    gt and predicted have shape [base, level_1, ..., level_K] x time x object x xy,
    and NaN marks a ground-truth position that cannot be measured. Visibility
    states are 1 for a visible object, 0 for an object that is absent from the
    generated video and -1 for an unknown state. An absent object counts as a
    failure with a normalized squared error of at least one.
    """
    gt = np.asarray(gt, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    support = np.isfinite(gt[1:]).all(-1) & np.isfinite(gt[0]).all(-1)[None]
    support[:, 0] = False
    counts = support.sum(axis=1)
    result = {'support_frames': counts.tolist(), 'S': None, 'E': None}
    if np.any(counts < min_support):
        return dict(result, status='gt_support_insufficient')
    d = gt[1:] - gt[0]
    dh = predicted[1:] - predicted[0]

    def mean_over_support(value):
        return np.array([[value[k, :, o][support[k, :, o]].mean() for o in range(gt.shape[2])]
                         for k in range(gt.shape[0] - 1)]).mean(axis=1)

    s = float(np.sqrt(mean_over_support(np.sum(d * d, axis=-1)).mean()))
    normalizer = max(s, float(response_floor_px))
    finite = np.isfinite(predicted).all(-1)
    visibility = np.where(finite, 1, -1) if predicted_visibility is None else np.asarray(predicted_visibility)
    unknown = (visibility[1:] == -1) | (visibility[0] == -1)[None]
    missing = (visibility[1:] == 0) | (visibility[0] == 0)[None]
    result.update(gt_response_px=s, normalizer_px=normalizer)
    if np.any(support & unknown):
        return dict(result, status='tracking_incomplete')
    error = np.maximum(1., np.sum(d * d, axis=-1) / normalizer ** 2)
    known = ~missing & ~unknown
    error[known] = np.sum((dh - d)[known] ** 2, axis=-1) / normalizer ** 2
    E = float(np.sqrt(mean_over_support(error).mean()))
    return dict(result, status='measurable', S=max(0., 1. - E), E=E,
                failure_fraction=float(mean_over_support(missing.astype(float)).mean()))


def group_key(group):
    return group['base_id'], group['parameter'], group['target_object_id']


def aggregate_groups(groups, rows):
    """Average one method's group scores over targets, then parameters, then bases."""
    by = {group_key(row): row for row in rows}
    hierarchy = {}
    for group in groups:
        hierarchy.setdefault(group['base_id'], {}).setdefault(group['parameter'], []).append(group_key(group))

    def complete_mean(items, field):
        values = [x.get(field) for x in items]
        return float(np.mean(values)) if values and all(v is not None for v in values) else None

    bases, pending = [], []
    for base_id, params in hierarchy.items():
        local = []
        for parameter, keys in params.items():
            selected = [by.get(k, dict(status='observation_missing')) for k in keys]
            unknown = [k for k, r in zip(keys, selected) if r.get('status') != 'measurable']
            pending.extend(dict(base_id=k[0], parameter=k[1], target_object_id=k[2],
                                status=by.get(k, {}).get('status', 'observation_missing')) for k in unknown)
            record = dict(base_id=base_id, parameter=parameter)
            for field in ('S', 'E', 'failure_fraction'):
                record[field] = None if unknown else float(np.mean([r[field] for r in selected]))
            local.append(record)
        base = dict(base_id=base_id)
        for field in ('S', 'E', 'failure_fraction'):
            base[field] = complete_mean(local, field)
        bases.append(base)
    result = dict(groups=len(groups), scored_groups=len(groups) - len(pending),
                  status='complete' if not pending else 'pending', pending=pending, per_base=bases)
    for field in ('S', 'E', 'failure_fraction'):
        result[field] = complete_mean(bases, field)
    return result
