"""Compute the sweep score of each method from tracked object centers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
try:
    from .validate import groups_from_selection
    from .sweep_response import aggregate_groups, score_group
except ImportError:
    from validate import groups_from_selection
    from sweep_response import aggregate_groups, score_group


def load_gt(benchmark, case, protocol):
    with np.load(benchmark / 'sweep' / 'gt' / f'{case}.npz', allow_pickle=False) as archive:
        centers = archive['centers'].astype(np.float64)
        centers[archive['area'] < protocol['min_mask_area_px']] = np.nan
    return centers


def score(benchmark, observations, methods, groups=None):
    """Read ground-truth and tracked centers; no video decoding or GPU."""
    benchmark, observations = Path(benchmark), Path(observations)
    protocol = json.loads((benchmark / 'sweep' / 'protocol.json').read_text())
    if groups is None:
        groups = groups_from_selection(json.loads((benchmark / 'selection.json').read_text()))
    options = dict(min_support=protocol['min_support'], response_floor_px=protocol['response_floor_px'])
    rows, gt_cache, tracked = [], {}, {}
    for group in groups:
        cases = [c['case_id'] for c in [group['base']] + group['levels']]
        for case in cases:
            if case not in gt_cache:
                gt_cache[case] = load_gt(benchmark, case, protocol)
        gt = np.stack([gt_cache[c] for c in cases])
        for method in methods:
            row = dict(method=method, base_id=group['base_id'], parameter=group['parameter'],
                       target_object_id=group['target_object_id'], cases=cases)
            try:
                for case in cases:
                    if (method, case) not in tracked:
                        with np.load(observations / method / f'{case}.npz', allow_pickle=False) as archive:
                            tracked[method, case] = archive['centers'], archive['visibility']
                centers = np.stack([tracked[method, c][0] for c in cases])
                visibility = np.stack([tracked[method, c][1] for c in cases])
                row.update(score_group(gt, centers, predicted_visibility=visibility, **options))
            except FileNotFoundError:
                row.update(status='observation_missing', S=None, E=None)
            rows.append(row)
    summary = [dict(method=m, **aggregate_groups(groups, [r for r in rows if r['method'] == m])) for m in methods]
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True, help='downloaded benchmark directory')
    parser.add_argument('--observations', type=Path, required=True,
                        help='directory with <method>/<case_id>.npz holding centers and visibility')
    parser.add_argument('--methods', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary, rows = score(args.benchmark, args.observations, args.methods)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (args.out / 'per_group.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    for item in summary:
        print(item['method'], 'S', item['S'], 'E', item['E'])


if __name__ == '__main__':
    main()
