"""Offline simulation-clock comparison. Never import this module in the online node."""

import argparse
from bisect import bisect_left
import csv
import json
import math
from numbers import Integral

import numpy as np


def validate(rows, width, source):
    if not rows:
        raise ValueError(f'Empty trajectory: {source}')
    previous = 0
    for t, values in rows:
        if (not isinstance(t, Integral) or t <= previous or len(values) != width
                or not all(map(math.isfinite, values))):
            raise ValueError(f'Bad timestamp or value in {source} at {t}')
        previous = t


def load(path, columns):
    rows = []
    with open(path, encoding='utf-8', newline='') as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {'stamp_ns', *columns}.issubset(fields):
            raise ValueError(f'Missing or duplicate CSV columns in {path}')
        for row in reader:
            try:
                if None in row:
                    raise ValueError('extra CSV value')
                rows.append((int(row['stamp_ns']), tuple(float(row[key]) for key in columns)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Bad timestamp or value in {path}:{reader.line_num}') from exc
    validate(rows, len(columns), path)
    return rows


def summary(values):
    return {'rms': float(np.sqrt(np.mean(np.square(values)))),
            'p95': float(np.percentile(values, 95)), 'max': max(values)}


def coverage(times, begin, end):
    """Report endpoint span separately from gaps; span is not uptime."""
    first, last = times[0] - begin, end - times[-1]
    interval = max((b - a for a, b in zip(times, times[1:])), default=None)
    return {'count': len(times), 'first_ns': times[0], 'last_ns': times[-1],
            'first_gap_s': first * 1e-9, 'last_gap_s': last * 1e-9,
            'max_interval_s': interval * 1e-9 if interval is not None else None,
            'max_gap_s': max(first, last, interval or 0) * 1e-9,
            'span_ratio': (times[-1] - times[0]) / (end - begin) if end > begin else None}


def compare(samples, truth, start, tolerance_ns, *, window_ns=None):
    """Odometry origin is the supplied start pose, never fitted to ground truth."""
    validate(samples, 6, 'trajectory')
    validate(truth, 3, 'truth')
    if not all(map(math.isfinite, (*start, tolerance_ns))) or tolerance_ns < 0:
        raise ValueError('invalid start or skew')
    if window_ns is None:
        begin, end = min(samples[0][0], truth[0][0]), max(samples[-1][0], truth[-1][0])
    else:
        begin, end = window_ns
        if not (isinstance(begin, Integral) and isinstance(end, Integral) and 0 <= begin < end):
            raise ValueError('Expected a positive-duration simulation window in nanoseconds')
        samples = [(t, v) for t, v in samples if begin <= t <= end]
        truth = [(t, v) for t, v in truth if begin <= t <= end]
        if not samples or not truth:
            missing = 'trajectory' if not samples else 'truth'
            raise ValueError(f'No {missing} samples in requested window')
    times = [t for t, _ in truth]
    errors = {'amcl_m': [], 'odom_m': [], 'amcl_rad': [], 'odom_rad': []}
    per_sample = []
    matched = []
    sx, sy, a = start
    c, s = math.cos(a), math.sin(a)
    for t, (x, y, yaw, ox, oy, oyaw) in samples:
        j = bisect_left(times, t)
        k = min((i for i in (j-1, j) if 0 <= i < len(times)), key=lambda i: abs(times[i]-t))
        gap = abs(times[k] - t)
        row = {'stamp_ns': t, 'truth_stamp_ns': times[k], 'skew_ns': gap}
        per_sample.append(row)
        if gap > tolerance_ns:
            row['status'] = 'skew_exceeded'
            continue
        row['status'] = 'matched'
        matched.append(row)
        tx, ty, theta = truth[k][1]
        for label, px, py, h in (
                ('amcl', x, y, yaw), ('odom', sx+c*ox-s*oy, sy+s*ox+c*oy, a+oyaw)):
            errors[label + '_m'].append(math.hypot(px - tx, py - ty))
            errors[label + '_rad'].append(abs(math.remainder(h - theta, math.tau)))
        row['errors'] = {name: values[-1] for name, values in errors.items()}
    if not matched:
        raise ValueError('No synchronized samples')
    fixes = coverage([t for t, _ in samples], begin, end)
    window = {'start_ns': begin, 'end_ns': end, 'duration_s': (end - begin) * 1e-9,
              'requested': window_ns is not None, 'fixes': fixes,
              'truth': coverage(times, begin, end),
              'matched': coverage([r['stamp_ns'] for r in matched], begin, end)}
    return {'samples': len(samples), 'matched': len(matched),
            'matched_ratio': len(matched) / len(samples),
            'unique_truth_matches': len({r['truth_stamp_ns'] for r in matched}),
            'tolerance_ns': tolerance_ns, 'max_skew_ns': max(r['skew_ns'] for r in matched),
            'max_fix_interval_s': fixes['max_interval_s'], 'window': window,
            'start_pose': start, 'per_sample': per_sample,
            'errors': {name: summary(values) for name, values in errors.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory')
    parser.add_argument('truth')
    parser.add_argument('--start', nargs=3, type=float, default=(-0.4, 0.0, 0.0))
    parser.add_argument('--max-skew-ms', type=float, default=20.0)
    parser.add_argument('--window-ns', nargs=2, type=int, metavar=('BEGIN', 'END'),
                        help='Inclusive simulation time range; default: both files in full')
    args = parser.parse_args()
    axes = ['x', 'y', 'yaw']
    try:
        samples = load(args.trajectory, axes + ['odom_' + k for k in axes])
        truth = load(args.truth, axes)
        result = compare(samples, truth, args.start, args.max_skew_ms * 1e6,
                         window_ns=args.window_ns)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
