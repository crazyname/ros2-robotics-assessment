"""Offline comparison on the two original first-rack captures. No command path."""
import argparse
from base64 import b64encode
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import struct
import tarfile
from types import SimpleNamespace as NS
import zipfile

import numpy as np

from m1_rack_cloud import RackCloud
from m1_rack_route_search import MIN_COLUMNS, search_first_rack
from m1_wall_fit_advisory import (NativeWallRow, OriginalPose, WallFitRejected,
                                  qualify_native_wall_row)
from m1_wall_visibility import WallVisibility
from p12_plan import Grid, config


# Only the original, previously audited Actions ZIPs are accepted. No extraction.
CAPTURES = {
    '0577c7a96fa947a72f5a048654ac92a611ade3cf177d4ac829f8ff503ac55e49': 50255587647,
    '14af1d94ecb6d615b99ca276dae367fc02533ea0419909e8a8af4c19b3eebe17': 50253840698,
}


def read_capture(path):
    if path.stat().st_size not in (5148280, 5727765):
        raise ValueError('expected original rack artifact ZIP')
    data = path.read_bytes()
    run = CAPTURES.get(sha256(data).hexdigest())
    if not run:
        raise ValueError('unknown rack artifact digest')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        payload = archive.read(archive.namelist()[0])
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as tape:
        keys = ['p11-inputs.csv', 'poses.csv', 'observations.jsonl', 'native-chassis-audit.json']
        if run == 50255587647:
            keys.append('native-ring-cloud.bin')
        return run, {key: tape.extractfile('m1/' + key).read() for key in keys}


def ring_frames(blob):
    """Restore the recorded PointCloud2 layout and its original ingress time."""
    offset = 0
    while offset < len(blob):
        size, = struct.unpack_from('<I', blob, offset)
        offset += 4
        header = json.loads(blob[offset:offset+size])
        offset += size
        sec, nanosec = divmod(header['stamp_ns'], 10**9)
        cloud = NS(header=NS(frame_id=header['frame_id'], stamp=NS(sec=sec, nanosec=nanosec)),
                   width=header['width'], height=header['height'], row_step=header['row_step'],
                   point_step=header['point_step'], is_bigendian=header['bigendian'],
                   fields=[NS(name=n, offset=o, datatype=d, count=c)
                           for n, o, d, c in header['fields']],
                   data=memoryview(blob)[offset:offset+header['bytes']])
        offset += header['bytes']
        yield header['tier'], RackCloud.from_message(cloud, header['ingress_ns'])


def proposals(inputs, model):
    ev = defaultdict(list)
    for line in inputs['observations.jsonl'].splitlines():
        event = json.loads(line)
        ev[event['event']].append(event)
    route, = ev['rack_route']
    pairs = [p for p in ev['pair'] if p['rx_ns'] >= route['rx_ns']]
    frames, region = {}, []
    for tier, frame in ring_frames(inputs.get('native-ring-cloud.bin', b'')):
        frames[frame.row.stamp_ns] = frame
        if tier == 'gap':
            region.append(frame.row.stamp_ns)

    traces = defaultdict(list)
    for row in csv.DictReader(io.StringIO(inputs['p11-inputs.csv'].decode())):
        traces[row['event'], int(row['source_stamp_ns'])].append(row)
    profile, = [v[0] for (name, _), v in traces.items() if name == 'native_wall_profile']
    step = float(profile['detail'].split('step_rad=')[1].split(';')[0])
    for row in csv.DictReader(io.StringIO(inputs['poses.csv'].decode())):
        traces['pose', int(row['stamp_ns'])].append(row)
    # A pose row by itself is not evidence that the original wheel message existed.
    wheels = defaultdict(list)
    for kind in ('authority', 'liveness', 'ready', 'rack_stop'):
        for row in ev['passive_odom_' + kind]:
            wheels[row['stamp']].append(row)

    def joined(pair):
        stamp = pair['stamp']
        records = [traces[k, stamp] for k in ('cloud', 'native_wall_ranges', 'amcl',
                                              'guarded_fix', 'pose')]
        if not wheels[stamp] or any(len(v) != 1 for v in records):
            raise WallFitRejected('absent_or_nonunique_same_stamp')
        cloud, scan, amcl, _, pose = (v[0] for v in records)
        witness = min(wheels[stamp], key=lambda e: e['rx_ns'])
        if witness['rx_ns'] > pair['rx_ns']:
            raise WallFitRejected('wheel_witness_after_pair')
        odom = tuple(float(pose['odom_' + k]) for k in ('x', 'y', 'yaw'))
        prior = tuple(float(pose[k]) for k in ('x', 'y', 'yaw'))
        if (cloud['receipt_steady_ns'] != scan['receipt_steady_ns'] or amcl['detail'] != 'map'
                or math.dist(odom, witness['odom_xyyaw']) > 1e-9
                or math.dist(prior, pair['pose']) > 1e-10):
            raise WallFitRejected('inconsistent_source')
        native = NativeWallRow(stamp, int(scan['receipt_steady_ns']), cloud['detail'],
                               step, scan['detail'])
        if stamp in frames and native != frames[stamp].row:
            raise ValueError(f'raw cloud does not reproduce the original wall row at {stamp}')
        return (native, OriginalPose(stamp, witness['source_joint_rx_ns'],
                                     (odom[0] - .4, odom[1], odom[2])),
                OriginalPose(stamp, int(amcl['receipt_steady_ns']), prior))

    high, pixel, neighbor, combined, synthetic = {}, {}, {}, {}, {}
    results = {'high': high, 'pixel_high': pixel}
    if frames:
        results.update(neighbor=neighbor, pixel_neighbor=combined)
    joined_rows = {}
    for p in pairs:
        t = p['stamp']
        try:
            joined_rows[t] = joined(p)
        except WallFitRejected as exc:
            for sample in (*results.values(), synthetic):
                sample[t] = str(exc)
    # Independently test the visibility model with synthetic rays. Never feed
    # its ranges to a measured proposal or include its output in truth scoring.
    predicted = model.predict_ranges([wheel.map_xyyaw for _, wheel, _ in joined_rows.values()])
    predictions = dict(zip(joined_rows, predicted, strict=True))
    for p in pairs:
        t = p['stamp']
        if t not in joined_rows:
            continue
        row, wheel, amcl = joined_rows[t]
        now = dict(asof_sim_ns=p['sim_ns'], asof_ingress_ns=p['rx_ns'])
        predicted_row = replace(row, ranges_f32le_b64=b64encode(predictions[t].astype('<f4')).decode())
        for output, scan, calibrated in ((high, row, False), (pixel, row, True),
                                         (synthetic, predicted_row, False)):
            try:
                output[t] = qualify_native_wall_row(scan, wheel, amcl, pixel_angles=calibrated, **now)
            except WallFitRejected as exc:
                output[t] = str(exc)
        if frames:
            # Where the capture was sparse, evaluate the available high
            # returns only. Never borrow a low observation from another time.
            for output, base, calibrated in ((neighbor, high, False), (combined, pixel, True)):
                if t not in frames:
                    output[t] = base[t]
                    continue
                try:
                    output[t] = frames[t].propose(wheel, amcl, pixel_angles=calibrated, **now)
                except WallFitRejected as exc:
                    output[t] = str(exc)
    return pairs, region, results, synthetic


def gap(times):
    if len(times) < 2:
        return None
    a, b = max(zip(times, times[1:]), key=lambda pair: pair[1]-pair[0])
    return dict(ms=(b-a)/1e6, begin_ns=a, end_ns=b)


def forecast_report(pairs, high, synthetic, model, cfg):
    def accepted(rows):
        return sorted(t for t, value in rows.items() if not isinstance(value, str))

    real, predicted = accepted(high), accepted(synthetic)
    report = dict(predicted_solved=len(predicted), predicted_gap=gap(predicted),
                  different_decisions=len(set(real) ^ set(predicted)))
    # Compare the same first-arc headings and cross-track deviations at a
    # delayed turn. This is a geometric counterfactual, never a new run.
    first_gap = gap(real)
    arc = np.asarray([p['pose'] for p in pairs
                      if first_gap['begin_ns'] < p['stamp'] < first_gap['end_ns']])
    if not len(arc):
        return report
    search = search_first_rack(Grid(cfg, cfg['bar_gap']), cfg, (*cfg['start_center'], 0.), model)
    for name, trial in [('baseline', search.baseline), ('candidate', search.candidate)]:
        if trial is None:
            continue
        offset = trial.plan.front[2][0]-search.baseline.plan.front[2][0]
        counts = model.counts(arc + [offset, 0., 0.])
        report[name] = dict(shift_m=offset, samples=len(arc),
                            min_columns_xy=counts.min(axis=0).tolist(),
                            weak=int(np.count_nonzero(counts.min(axis=1) < MIN_COLUMNS)))
    return report


def score(result, stamps, truth):
    """Score against both original endpoints, without interpolation or best-side selection."""
    times = [r[0] for r in truth]
    rejected, errors, solved, unscored = {}, {}, [], []
    for t in stamps:
        proposal = result[t]
        if isinstance(proposal, str):
            rejected[t] = proposal
            continue
        solved.append(t)
        i = bisect_left(times, t)
        if i < len(times) and times[i] == t:
            matched = truth[i:i+1]
        elif 0 < i < len(times) and max(t-times[i-1], times[i]-t) <= 20_000_000:
            matched = truth[i-1:i+1]
        else:
            unscored.append(t)
            continue
        x, y, yaw = proposal.map_xyyaw
        xy = max(math.hypot(x-r[2], y-r[3]) for r in matched)
        angle = 0.
        for r in matched:
            a, b, c, d = r[5:]
            heading = math.atan2(2*(d*c+a*b), 1-2*(b*b+c*c))
            angle = max(angle, abs(math.remainder(yaw-heading, math.tau)))
        errors[t] = xy, angle

    return dict(pairs=len(stamps), solved=len(solved), scored=len(errors),
                worst_solution_gap=gap(solved), worst_scored_gap=gap(list(errors)),
                max_xy_mm=max((1000*v[0] for v in errors.values()), default=None),
                max_yaw_rad=max((v[1] for v in errors.values()), default=None),
                bounds_violations=sum(x > .008 or a > .012 for x, a in errors.values()),
                rejected=Counter(rejected.values()), rejected_ns=rejected,
                missing_truth_bracket_ns=unscored)


def replay(path):
    run, inputs = read_capture(path)
    audit = inputs.pop('native-chassis-audit.json')
    cfg = config()
    model = WallVisibility(cfg)
    pairs, region, results, synthetic = proposals(inputs, model)
    high = results['high']
    report = {'run': run, 'motion_authorized': False,
              'synthetic_high_only': forecast_report(pairs, high, synthetic, model, cfg)}
    truth = json.loads(audit)['rows']
    for name, stamps in [('route', sorted(high)), ('ring_window', region)]:
        if not stamps:
            continue
        report[name] = {}
        for label, values in results.items():
            summary = score(values, stamps, truth)
            summary['gained'] = sum(isinstance(high[t], str) and not isinstance(values[t], str)
                                    for t in stamps)
            summary['lost'] = sum(isinstance(values[t], str) and not isinstance(high[t], str)
                                  for t in stamps)
            report[name][label] = summary
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact_zip', type=Path)
    print(json.dumps(replay(parser.parse_args().artifact_zip), indent=2, allow_nan=False))
