"""Replay archived P9 evidence without ROS, Gazebo or GPU dependencies."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

TOOLS = Path(__file__).resolve().parent
EVIDENCE = TOOLS.parent / 'docs/evidence/p9-regression'


def replay(name, script, source):
    actual = subprocess.check_output([sys.executable, TOOLS / script, source], text=True)
    if actual != (EVIDENCE / (name + '.csv')).read_text():
        raise ValueError(f'{name}: summary differs from original data')
    return list(csv.DictReader(io.StringIO(actual)))


def main():
    with tempfile.TemporaryDirectory() as tmp, ZipFile(EVIDENCE / 'runs.zip') as archive:
        archive.extractall(tmp)
        root = Path(tmp)
        with ZipFile(EVIDENCE / 'offset.zip') as extra:
            extra.extractall(tmp)
        weights = TOOLS.parent / 'vision/runs/formal/fit/weights/best.pt'
        release_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
        provenance_path = weights.parents[2] / 'weight-provenance.json'
        if provenance_path.is_file():
            provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
            if release_hash != provenance['release_checkpoint_sha256']:
                raise ValueError('Published checkpoint digest mismatch')
            # The recorded trials used the original checkpoint; the release only
            # changes path metadata. Compare the archived digest, not a new one.
            weight_hash = provenance['source_checkpoint_sha256']
        else:
            weight_hash = release_hash
        controllers = set()
        names = ['tool', 'instrument', 'food', 'medicine']
        plans = {
            'compare': [[name, mm] for name in names[:2] for mm in (10, 20)] * 3,
            'final': [[name, 10] for name in names] * 3,
            'offset': [[name, 10, 41, dy] for name in names for dy in (-.03, .03)],
            'track-tool': [['tool', 10, 41, -.03]],
            'track-check': [['instrument', 10, 41, .03]],
            'margin': [['food', 8, 41, -.03]],
        }
        for phase, expected in plans.items():
            batch = root / ('p9-' + phase)
            schedule = json.loads((batch / 'schedule.json').read_text())
            if sorted(schedule) != sorted(expected):
                raise ValueError(f'{phase}: unexpected trial counts')
            rows = replay(phase, 'report_batch.py', batch)
            for row in rows:
                case = batch / row['case']
                if (row['outcome'] in ('pending', 'missing or inconsistent field settings')
                        or not (case / 'settings.txt').is_file()):
                    raise ValueError(f'Incomplete trial: {case}')
                settings = (case / 'settings.txt').read_text().splitlines()
                if 'seed' in row:
                    side = {'food': 1, 'medicine': -1}.get(row['category'], 0)
                    threshold = '0.07' if side or phase.startswith('track-') else '0.3253253253253253'
                    if (f'side_search={side}' not in settings or
                            f'tracking_confidence={threshold}' not in settings or
                            'confidence=0.3253253253253253' not in settings):
                        raise ValueError(f'Unexpected search configuration: {case}')
                controllers.add(settings[3].split()[0])
                if (settings[0] != 'target=' + row['category']
                        or settings[2] != f"tolerance={int(row['mm']) / 1000}"
                        or settings[4].split()[0] != weight_hash):
                    raise ValueError(f'Inconsistent settings: {case}')
                if row['aligned'] == 'True':
                    if row['truth_in_window'] == '' or not (case / 'camera.mp4').stat().st_size:
                        raise ValueError(f'Missing evidence: {case}')
            print(phase, len(rows), 'trials verified')
        if len(controllers) != 1:
            raise ValueError('Alignment executable changed during regression')
        for name, folder in [('faults', 'p9-fault-89'), ('offset-faults', 'p9-offset-faults')]:
            faults = replay(name, 'report_faults.py', root / folder / 'trace.csv')
            print(name, len(faults), 'fault stops verified')


if __name__ == '__main__':
    main()
