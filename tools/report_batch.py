"""Offline evaluation for the fixed front row across field seeds. Never used to drive."""
import csv
import json
from math import atan2, cos, sin
from pathlib import Path
import re
import sys

NAMES = ('food', 'tool', 'instrument', 'medicine')


def poses(path):
    if not path.exists():
        return {}
    result = {}
    for block in path.read_text().split('--'):
        name = re.search(r'name: "([^"]+)"', block)
        if not name or 'position {' not in block:
            continue
        if name[1] == 'training_robot' and 'orientation {' not in block:
            continue

        def vector(key, axes):
            match = re.search(key + r' \{([^}]*)', block)
            fields = dict(re.findall(r'([xyzw]): (\S+)', match[1])) if match else {}
            return [float(fields.get(a, 0)) for a in axes]
        x, y, z, w = vector('orientation', 'xyzw')
        result[name[1]] = (*vector('position', 'xyz'),
                           atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    return result


def evaluate(root, index, category, mm, seed=None, offset=None):
    case = f'{index:02d}-{category}-{mm}'
    d = root / case
    row = dict(case=case, category=category, mm=mm, outcome='pending', aligned=False,
               lifted=False, wrong_lift=False, vision_x_mm='', vision_y_mm='',
               actual_x_mm='', actual_y_mm='', truth_in_window='', first_valid_s='', stop_s='', checks='', height_m='')
    if seed is not None:
        row.update(seed=seed, start_y_offset_m=offset)
    if not d.with_suffix('.json').exists():
        return row
    status = json.loads(d.with_suffix('.json').read_text())
    if seed is not None:
        settings = d / 'settings.txt'
        lines = settings.read_text().splitlines() if settings.exists() else []
        if f'seed={seed}' not in lines or f'start_y_offset={offset}' not in lines:
            row['outcome'] = 'missing or inconsistent field settings'
            return row
    result = d / 'result.json'
    if not result.exists():
        log = d / 'sim.log'
        if log.exists() and 'Switch controller timed out' in log.read_text():
            row['outcome'] = 'controller switch timeout'
        else:
            row['outcome'] = 'startup or process failure'
        return row
    data = json.loads(result.read_text())
    row['outcome'] = data.get('error', data['outcome'])
    if not (d / 'alignment.csv').exists():
        row['outcome'] = 'missing alignment record'
        return row
    with (d / 'alignment.csv').open(newline='') as stream:
        samples = list(csv.DictReader(stream))
    if samples:
        start = float(samples[0]['rgb_time'])
        valid = next((s for s in samples if s['state'] == '2'), None)
        if valid:
            row['first_valid_s'] = round(float(valid['rgb_time']) - start, 3)
        if data.get('zero_stamp'):
            row['stop_s'] = round(data['zero_stamp'] - start, 3)
    if (d / 'states.txt').is_file():
        row['checks'] = (d / 'states.txt').read_text().count('verifying stopped pose')
    if not data['settled_in_window']:
        return row
    row['vision_x_mm'] = round(1000*(data['x']-.445), 2)
    row['vision_y_mm'] = round(1000*data['y'], 2)
    target = f'cargo_{NAMES.index(category)}'
    before = poses(d / 'stopped-pose.txt')
    row['aligned'] = (data['class'] == category and data['outcome'] == 'aligned and stopped'
                      and data['tolerance'] == mm/1000
                      and max(abs(data['x']-.445), abs(data['y'])) <= mm/1000)
    if 'training_robot' in before and target in before:
        x, y, _, yaw = before['training_robot']
        dx, dy = before[target][0]-x, before[target][1]-y
        ex, ey = dx*cos(yaw)+dy*sin(yaw)-.445, dy*cos(yaw)-dx*sin(yaw)
        row['actual_x_mm'], row['actual_y_mm'] = round(1000*ex, 2), round(1000*ey, 2)
        row['truth_in_window'] = max(abs(ex), abs(ey)) <= mm/1000
    after = poses(d / 'lifted-pose.txt')
    raised = {name for name, pose in after.items() if pose[2] > .15}
    row['wrong_lift'] = bool(raised - {target})
    if target in after:
        row['height_m'] = round(after[target][2], 5)
    pickup = d / 'pickup.txt'
    row['lifted'] = (status['exit_code'] == 0 and raised == {target}
                     and all(f'cargo_{i}' in after for i in range(8)) and pickup.exists() and
                     'Seal retained at lift completion' in pickup.read_text())
    if not row['lifted']:
        row['outcome'] = 'pickup or evidence failed'
    return row


if __name__ == '__main__':
    batch = Path(sys.argv[1])
    schedule = json.loads((batch / 'schedule.json').read_text())
    rows = [evaluate(batch, i, *case) for i, case in enumerate(schedule, 1)]
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
