"""Check sampled commands and four wheel speeds in a live relay trace."""
import csv
from itertools import groupby
from pathlib import Path
import sys


def report(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        wheels = reader.fieldnames[-4:]
        phases = {phase: list(rows) for phase, rows in groupby(reader, lambda r: r['phase'])}
    if any(float(r[k]) for r in phases['second_publisher'] for k in ('linear', 'angular')):
        raise ValueError('Motion during publisher conflict')
    for phase in ('image', 'depth_image', 'missing_tf', 'stale', 'odom', 'duplicate'):
        if not any(float(r['linear']) > 0 for r in phases['before_' + phase]):
            raise ValueError('No initial movement for ' + phase)
        rows = phases[phase]
        start = float(rows[0]['sim_time'])
        last = len(rows)
        for r in reversed(rows):
            if (float(r['linear']) or float(r['angular']) or float(r['cmd_stamp']) <= start
                    or max(abs(float(r[w])) for w in wheels) >= .12):
                break
            last -= 1
        if last == len(rows) or float(rows[-1]['sim_time']) - float(rows[last]['sim_time']) < .2:
            raise ValueError('No sustained stop for ' + phase)
        yield phase, round(float(rows[last]['sim_time']) - start, 3), len(rows) - last


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['fault', 'stop_from_first_sample_s', 'stopped_samples'])
    writer.writerows(report(Path(sys.argv[1])))
