"""Post-exit measurements for an isolated local M1 trial. No ROS imports."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import atan2, cos, dist, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from m1_navigation import TRACK_LIMIT, require
from m1_native_pose_audit import BIN_NS, FIELDS, MODEL, SHORT_BIN_NS, TOPIC
from p12_plan import config
from replay_m1_rack import score


def checked_tape(path, model):
    tape = json.loads(path.read_text())
    truth = tape['rows']
    digest = sha256(json.dumps(truth, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    require(tape['schema'] == 'stock_gz_chassis_pose_audit/v1' and
            (tape['model'], tape['topic'], tuple(tape['fields'])) == (model, TOPIC, FIELDS)
            and digest == tape['rows_sha256'] and not tape['failure'] and truth
            and 0 < tape['mission_exit_rx_ns'] <= tape['audit_sealed_rx_ns']
            and 0 < truth[0][1] <= truth[-1][1] <= tape['audit_sealed_rx_ns']
            and tape['model_id'] > 0
            and all(len(r) == len(FIELDS) and type(r[0]) is int and type(r[1]) is int
                    and r[0] >= 0 and abs(dist(r[5:], (0.,)*4)-1.) <= 1e-4 for r in truth)
            and all(a[0] < b[0] and a[1] < b[1] for a,b in zip(truth, truth[1:])),
            'invalid_native_tape')
    return tape


def box_vertices(rows, half):
    """World XYZ of all corners, with the four physical bottom corners first."""
    offsets = half*np.array([(x, y, z) for z, x, y in product((-1., 1.), repeat=3)])
    q = rows[:, None, 5:9]
    q = q/np.linalg.norm(q, axis=2, keepdims=True)
    axis = q[:, :, :3]
    return (rows[:, None, 2:5] + offsets +
            2*np.cross(axis, np.cross(axis, offsets) + q[:, :, 3:]*offsets))


def passage(cfg, times, xy, extent):
    """Require a single complete crossing inside the aperture, including footprint."""
    x = xy[:, 0] - cfg['bar_x']
    radius = cfg['bar_diameter']/2 + .0004  # Include the rail stripes.
    overlapping = abs(x) <= radius + extent[:, 0]
    margin = cfg['bar_gap']/2 - abs(xy[overlapping, 1]) - extent[overlapping, 1]
    crossings = np.flatnonzero(np.diff(x >= 0))
    complete = (x[0]+extent[0, 0] < -radius and x[-1]-extent[-1, 0] > radius
                and len(crossings) == 1 and len(margin) and margin.min() > 0)
    bracket = [int(t) for t in times[crossings[0]:crossings[0]+2]] if len(crossings) == 1 else None
    return dict(passed=bool(complete), crossings=len(crossings), samples=int(overlapping.sum()),
                crossing_bracket_ns=bracket,
                min_side_margin_mm=1000*float(margin.min()) if len(margin) else None)


def held_motion(cfg, chassis, load):
    """Independent native evidence. Cargo is sampled on a subset of chassis stamps."""
    idx = np.searchsorted(chassis[:, 0], load[:, 0])
    require(idx[-1] < len(chassis) and np.array_equal(chassis[idx, 0], load[:, 0]),
            'unpaired_native_cargo')
    x, y, z, w = chassis[:, 5:9].T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = (load[:, 2:4]-chassis[idx, 2:4]).T
    relative = np.column_stack((c[idx]*dx+s[idx]*dy, c[idx]*dy-s[idx]*dx,
                                load[:, 4]-chassis[idx, 4]))
    drift = np.linalg.norm(relative-relative[0], axis=1).max()
    # Same level-base body and raised-arm envelopes as the P16 sweep, evaluated
    # on native chassis samples. Use the actual tilted cube for the payload.
    def envelope(offset, length, width):
        center = chassis[:, 2:4] + offset*np.column_stack((c, s))
        extent = np.column_stack((length*abs(c)+width*abs(s), length*abs(s)+width*abs(c)))
        return passage(cfg, chassis[:, 0], center, extent)

    vertices = box_vertices(load, cfg['box_size']/2)
    extents = abs(vertices[:, :, :2]-load[:, None, 2:4]).max(axis=1)
    rail = dict(chassis=envelope(0., .275, .170), arm=envelope(.35, .18, .055),
                box=passage(cfg, load[:, 0], load[:, 2:4], extents))
    jump = max(np.linalg.norm(np.diff(a[:, 2:4], axis=0), axis=1).max(initial=0.)
               for a in (load, chassis))

    def max_tilt(a):
        q = a[:, 5:9]
        return 2*float(np.arctan2(np.linalg.norm(q[:, :2], axis=1),
                                 np.linalg.norm(q[:, 2:], axis=1)).max())

    return dict(samples=len(load), start_ns=int(load[0, 0]), stop_ns=int(load[-1, 0]),
                min_bottom_mm=1000*float(vertices[:, :, 2].min()),
                max_chassis_tilt_rad=max_tilt(chassis), max_box_tilt_rad=max_tilt(load),
                max_relative_drift_mm=1000*float(drift), max_step_mm=1000*float(jump), rail=rail)


def delivery(report, summary, events, cfg, model, truth, poses):
    """Check a single stock item after exit. Never set online mission completion."""
    category = summary.get('target_class', 'tool')
    failed = []
    result = dict(verified=False, failed=failed, model=model, category=category)
    if (report['mission_exit'] or report['failure'] or report['tape_capped']
            or summary.get('released_pending_audit') is not True or events['arm_fault']):
        failed.append('incomplete_trial')
    if len(events['pick_lifted']) != 1:
        failed.append('unconfirmed_pickup')
        return result
    dock = report.get('dock', {})
    expected = cfg['storage_rows'][0], cfg['storage_columns'][cfg['near_order'].index(category)]
    if (dock.get('model') != model or not dock.get('docked') or dist(poses[0][2:4], expected) > .002
            or report.get('raised_models') != [model]):
        failed.append('wrong_pickup')
    if any(max(m['max_xy_m'], m['max_rise_m']) > .002
           for name, m in report['cargo'].items() if name != model):
        failed.append('other_cargo_moved')

    edges = events['arm_seal_edge']
    if len(edges) == 1 and edges[0]['sealed'] is True:
        failed.append('no_release_feedback')
    elif (len(edges) != 2 or edges[0]['sealed'] is not True or edges[1]['sealed'] is not False
          or edges[1]['sequence'] != edges[0]['sequence']+1):
        failed.append('missing_or_broken_seal')
    if any(len(events[k]) != 1 for k in ('carry_arrived', 'place_retracted')):
        failed.append('incomplete_delivery_events')
    # A stopped or interrupted attempt still gets the actual carried trajectory.
    lift = events['pick_lifted'][0]['stamp']
    arrival = events['carry_arrived'][0]['stamp'] if events['carry_arrived'] else None
    stop = poses[-1][0] if arrival is None else arrival
    result.update(lift_ns=lift, arrival_ns=arrival)
    if not poses[0][0] < lift < stop <= poses[-1][0]:
        failed.append('invalid_delivery_timeline')
        return result
    result['carry_commands'] = sum(lift <= c['sim_ns'] <= stop for c in events['passive_odom_authority'])
    if not result['carry_commands'] or report.get('stale_commands'):
        failed.append('invalid_motion_bindings')
    rows = np.asarray(poses)
    times = rows[:, 0]
    result['max_sample_gap_ms'] = float(np.diff(times).max())/1e6
    # Two samples in adjacent 20 ms bins can be almost 40 ms apart.
    if result['max_sample_gap_ms'] > 2*BIN_NS/1e6:
        failed.append('cargo_coverage_gap')
    lo = np.searchsorted(times, lift, side='right')-1
    hi = np.searchsorted(times, stop)+1
    load = rows[lo:hi]
    chassis = np.asarray([r for r in truth if load[0, 0] <= r[0] <= load[-1, 0]])
    held = result['held'] = held_motion(cfg, chassis, load)
    held['min_rise_mm'] = 1000*float(load[:, 4].min()-rows[0, 4])
    if (held['min_rise_mm'] < 60 or held['min_bottom_mm'] <= 0
            or held['max_relative_drift_mm'] > 10 or held['max_step_mm'] > 10):
        failed.append('unconfirmed_hold')
    if not all(x['passed'] for x in held['rail'].values()):
        failed.append('unconfirmed_rail_passage')

    if len(edges) != 2 or arrival is None or not events['place_retracted']:
        return result
    seal, release = (e['stamp'] for e in edges)
    end = events['place_retracted'][0]['stamp']
    result.update(seal_ns=seal, release_ns=release, retract_ns=end)
    if events['place_retracted'][0].get('category') != category:
        failed.append('wrong_category')
    if not poses[0][0] < seal < lift < arrival < release < end < poses[-1][0]:
        failed.append('invalid_delivery_timeline')
        return result

    # Require an observed half-second or more after retraction. Score every
    # remaining sample through shutdown, not one favorable pose or its center.
    settled = rows[times >= end]
    bottom = box_vertices(settled, cfg['box_size']/2)[:, :4]
    zone = cfg['zone_x'], cfg['zone_columns'][cfg['zone_order'].index(category)]
    margin = cfg['zone_size']/2 - abs(bottom[:, :, :2]-zone).max()
    drift = np.linalg.norm(bottom-bottom[-1], axis=2).max()
    level = abs(bottom[:, :, 2]).max()
    duration = settled[-1, 0]-settled[0, 0]
    result['placement'] = dict(samples=len(bottom), observed_ms=float(duration)/1e6,
                               min_zone_margin_mm=1000*float(margin),
                               max_floor_error_mm=1000*float(level),
                               max_corner_drift_mm=1000*float(drift))
    if duration < 500_000_000 or drift > .002 or level > .002 or margin < 0:
        failed.append('unconfirmed_placement')
    result['verified'] = not failed
    return result


def delivery_all(report, summary, events, cfg, truth, cargo_poses):
    """Independently verify continuous multi-item delivery inside one Gazebo run."""
    queue = summary.get('delivered_categories') or ['tool', 'instrument', 'food', 'medicine']
    failed = []
    items = {}
    if (report['mission_exit'] or report['failure'] or report['tape_capped']
            or summary.get('released_pending_audit') is not True or events['arm_fault']):
        failed.append('incomplete_trial')
    if report.get('stale_commands'):
        failed.append('stale_commands')

    front_models = {f'cargo_{i}' for i in range(4)}
    for name, m in report['cargo'].items():
        if name not in front_models and max(m['max_xy_m'], m['max_rise_m']) > .002:
            failed.append(f'rear_cargo_moved:{name}')

    lifts = events['pick_lifted']
    arrivals = events['carry_arrived']
    retracts = events['place_retracted']
    edges = events['arm_seal_edge']
    if len(lifts) != len(queue) or len(arrivals) != len(queue) or len(retracts) != len(queue):
        failed.append('item_event_count_mismatch')
    if len(edges) != 2 * len(queue):
        failed.append('seal_edge_count_mismatch')

    for idx, category in enumerate(queue):
        model = 'cargo_' + str(cfg['near_order'].index(category))
        poses = cargo_poses[model]
        rows = np.asarray(poses)
        times = rows[:, 0]
        item_failed = []
        item_res = dict(model=model, category=category, failed=item_failed)

        if idx < len(lifts) and idx < len(arrivals) and idx < len(retracts):
            lift = lifts[idx]['stamp']
            arrival = arrivals[idx]['stamp']
            retract = retracts[idx]['stamp']
            lo = np.searchsorted(times, lift, side='right') - 1
            hi = np.searchsorted(times, arrival) + 1
            load = rows[lo:hi]
            chassis = np.asarray([r for r in truth if load[0, 0] <= r[0] <= load[-1, 0]])
            held = held_motion(cfg, chassis, load)
            held['min_rise_mm'] = 1000 * float(load[:, 4].min() - rows[0, 4])
            item_res['held'] = held
            if (held['min_rise_mm'] < 60 or held['min_bottom_mm'] <= 0
                    or held['max_relative_drift_mm'] > 10 or held['max_step_mm'] > 10):
                item_failed.append('unconfirmed_hold')
            if not all(x['passed'] for x in held['rail'].values()):
                item_failed.append('unconfirmed_rail_passage')

            settled = rows[times >= retract]
            bottom = box_vertices(settled, cfg['box_size'] / 2)[:, :4]
            zone = cfg['zone_x'], cfg['zone_columns'][cfg['zone_order'].index(category)]
            margin = cfg['zone_size'] / 2 - abs(bottom[:, :, :2] - zone).max()
            drift = np.linalg.norm(bottom - bottom[-1], axis=2).max()
            level = abs(bottom[:, :, 2]).max()
            duration = settled[-1, 0] - settled[0, 0]
            item_res['placement'] = dict(
                samples=len(bottom),
                observed_ms=float(duration) / 1e6,
                min_zone_margin_mm=1000 * float(margin),
                max_floor_error_mm=1000 * float(level),
                max_corner_drift_mm=1000 * float(drift),
            )
            if duration < 500_000_000 or drift > .002 or level > .002 or margin < 0:
                item_failed.append('unconfirmed_placement')
            if retracts[idx].get('category') != category:
                item_failed.append('wrong_category')
        else:
            item_failed.append('missing_events')

        item_res['verified'] = not item_failed
        if item_failed:
            failed.append(f'{category}:' + ','.join(item_failed))
        items[category] = item_res

    # Official /clock elapsed time: behavior-tree start to last item suction release feedback
    start_ns = summary.get('mission_start_sim_ns')
    last_release_ns = None
    if edges and edges[-1].get('sealed') is False:
        last_release_ns = edges[-1]['stamp']
    total_sim_s = (
        float(last_release_ns - start_ns) / 1e9
        if (start_ns is not None and last_release_ns is not None and last_release_ns > start_ns)
        else None
    )
    if total_sim_s is None:
        failed.append('missing_official_clock_timing')

    # Total rail crossings of chassis (expected: 2*N - 1 = 7 for 4 items)
    chassis_arr = np.asarray(truth)
    x_rel = chassis_arr[:, 2] - cfg['bar_x']
    total_crossings = int(len(np.flatnonzero(np.diff(x_rel >= 0))))
    expected_crossings = 2 * len(queue) - 1
    if total_crossings != expected_crossings:
        failed.append(f'unexpected_rail_crossings:{total_crossings}!={expected_crossings}')

    return dict(
        verified=not failed and len(queue) == 4,
        failed=failed,
        queue=queue,
        items=items,
        mission_start_sim_ns=start_ns,
        last_release_sim_ns=last_release_ns,
        total_sim_elapsed_s=total_sim_s,
        total_rail_crossings=total_crossings,
        expected_rail_crossings=expected_crossings,
    )


def audit(directory):
    tape = checked_tape(directory/'native-chassis-audit.json', MODEL)
    truth, digest = tape['rows'], tape['rows_sha256']
    summary = json.loads((directory/'summary.json').read_text())
    events = defaultdict(list)
    with (directory/'observations.jsonl').open() as trace:
        for line in trace:
            row = json.loads(line)
            events[row['event']].append(row)
    fixes = {}
    for r in sorted(events['wall_candidate']+events['wall_rejected'], key=lambda r:r['rx_ns']):
        t = r['stamp']
        require(not fixes or t > last, 'out_of_order_fix')
        last = t
        if 'reason' in r:
            fixes[t] = r['reason']
        else:
            require(r['witness']['stamp'] == t, 'unmatched_wheel')
            fixes[t] = SimpleNamespace(map_xyyaw=r['pose'])
    require(fixes, 'no_wall_samples')
    nonzero = [c for c in events['cmd'] if c['v'] or c['w']]
    report = dict(trial=directory.parent.name, mission_exit=tape['mission_exit'],
                  failure=summary.get('failure'), tape_capped=tape['capped'],
                  native_digest=digest, wall=score(fixes, list(fixes), truth),
                  nonzero=len(nonzero),
                  withdrawals=len(events['wall_withdrawal']), recoveries=len(events['wall_reacquired']))
    by_stamp = {r['stamp']:r for r in events['wall_candidate']}
    commands = events['passive_odom_authority']
    bindings = []
    for cmd in commands:
        stamp = cmd['p11_stamp_ns']
        fix = by_stamp.get(stamp)
        require(fix and fix['pose'] == cmd['p11_pose'] and fix['rx_ns'] <= cmd['command_rx_ns'],
                'missing_command_wall_source')
        witness = fix['witness']
        first = min(fix['cloud_rx_ns'], fix['pose_rx_ns'], cmd['p11_rx_ns'],
                    witness['source_joint_rx_ns'], witness['source_graph_rx_ns'],
                    witness['source_clock_rx_ns'], witness['tf_rx_ns'], witness['wheel_rx_ns'])
        bindings.append((cmd['sim_ns']-stamp, cmd['command_rx_ns']-first))
    require(len(bindings) == len(nonzero) and
            all(a['command_rx_ns'] <= b['rx_ns'] and all(a[k] == b[k] for k in ('sim_ns','v','w'))
                for a,b in zip(commands, nonzero)), 'missing_or_extra_motion_binding')
    if bindings:
        report.update(max_command_sim_age_ms=max(a for a,b in bindings)/1e6,
                      max_command_steady_age_ms=max(b for a,b in bindings)/1e6,
                      stale_commands=sum(not (0<=a<120e6 and 0<=b<120e6) for a,b in bindings))
    if events['rack_route']:
        route = events['rack_route'][0]
        stop = (events['rack_view_reached'] or [events['cmd'][-1]])[0]
        start, end = route['stamp'], stop['sim_ns']
        samples = np.array([r[2:4] for r in truth if start <= r[0] <= end])
        path = np.asarray(route['executed'])
        delta = path[1:]-path[:-1]
        rel = samples[:,None,:]-path[:-1]
        u = ((rel*delta).sum(axis=2)/(delta**2).sum(axis=1)).clip(0,1)
        error = np.linalg.norm(rel-u[:,:,None]*delta, axis=2).min(axis=1)
        report.update(native_samples=len(samples), max_path_error_mm=1000*float(error.max()),
                      outside_tube=int((error>TRACK_LIMIT).sum()),
                      min_observed_m=min(r['nearest_m'] for r in events['pair'] if start<=r['stamp']<=end),
                      navigation=bool(events['rack_view_reached']),
                      goal_error_mm=1000*dist(samples[-1],route['goal'][:2]),
                      view=summary.get('rack_first_view_result'))
    delivering = tape.get('local_mode') in ('deliver', 'deliver_all')
    delivering_all = tape.get('local_mode') == 'deliver_all'
    if delivering or (directory/'native-cargo_0-audit.json').exists():
        measured, raised, ids = {}, [], {tape['model_id']}
        cargo_poses = {}
        if delivering:
            require(tape['bin_ns'] == SHORT_BIN_NS, 'wrong_delivery_sampling')
            cfg = config()
            if 'bar_gap' in summary:
                cfg = dict(cfg, bar_gap=float(summary['bar_gap']))
            # training_sim.field.world_document labels the near row in this
            # order. Use this only here, after the mission and children exit.
            category = summary.get('target_class', 'tool')
            model = 'cargo_' + str(cfg['near_order'].index(category))
            cargo_stamps = []
        for i in range(8):
            name = f'cargo_{i}'
            box = checked_tape(directory/f'native-{name}-audit.json', name)
            require(box['mission_exit_rx_ns'] == tape['mission_exit_rx_ns']
                    and box['mission_exit'] == tape['mission_exit']
                    and box['model_id'] not in ids and box['bin_ns'] == BIN_NS
                    and not box['capped'], 'incomplete_cargo_capture')
            ids.add(box['model_id'])
            poses = box['rows']
            if delivering:
                cargo_poses[name] = poses
                if not cargo_stamps:
                    cargo_stamps = [r[0] for r in poses]
                require(box.get('local_mode') == tape.get('local_mode') and cargo_stamps == [r[0] for r in poses],
                        'mismatched_delivery_capture')
                if name == model:
                    tool_poses = poses
            start = poses[0][2:5]
            if events['pick_lifted']:
                stamp = events['pick_lifted'][-1]['stamp']
                require(poses[0][0] < stamp < poses[-1][0], 'lift_outside_recording')
                sample = min(poses, key=lambda r: abs(r[0]-stamp)) if delivering else poses[-1]
                if sample[4]-start[2] >= .060:
                    raised.append(name)
            measured[name] = dict(start=start, end=poses[-1][2:5],
                                  max_rise_m=max(r[4] for r in poses)-start[2],
                                  max_xy_m=max(dist(r[2:4],start[:2]) for r in poses))
            if delivering:
                measured[name]['native_digest'] = box['rows_sha256']
        report['cargo'] = measured
        if events['dock_held'] and not delivering_all:
            # Bind once to the nearest initial box. Never switch targets between stops.
            stops = []
            for lock in events['dock_held']:
                t = lock['stamp']
                row = min(truth, key=lambda r: abs(r[0]-t))
                require(abs(row[0]-t) <= tape['bin_ns'], 'missing_dock_reference')
                x,y,z,w = row[5:9]
                a = atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                u,v = lock['point'][:2]
                center = row[2]+cos(a)*u-sin(a)*v, row[3]+sin(a)*u+cos(a)*v
                if not stops:
                    target = min(measured, key=lambda k: dist(center, measured[k]['start'][:2]))
                stops.append(1000*dist(center, measured[target]['start'][:2]))
            report['dock'] = dict(model=target, stops=len(stops), max_xy_error_mm=max(stops),
                                  final_xy_error_mm=stops[-1], docked=bool(summary.get('docked')))
        if events['pick_lifted']:
            report['raised_models'] = raised
        if delivering_all:
            report['delivery_all'] = delivery_all(report, summary, events, cfg, truth, cargo_poses)
        elif delivering:
            report['delivery'] = delivery(report, summary, events, cfg, model, truth, tool_poses)
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path, help='trial directory with m1 subdirectory')
    print(json.dumps(audit(parser.parse_args().evidence/'m1'), indent=2, allow_nan=False))
