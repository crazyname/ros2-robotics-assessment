#!/usr/bin/env python3
"""Verify tracked delivery artifacts with only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'docs' / 'SHA256SUMS'


def digest(path):
    if path.suffix == '.csv':
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='refresh the artifact list before release')
    args = parser.parse_args()
    formal = ROOT / 'vision/runs/formal'
    experiment = json.loads((formal / 'experiment.json').read_text(encoding='utf-8'))
    weights = formal / 'fit/weights/best.pt'
    if digest(weights) != experiment['weights_sha256']:
        raise SystemExit('Formal weights differ from experiment.json')
    artifacts = [weights, formal / 'experiment.json', formal / 'fit/args.yaml',
                 formal / 'fit/results.csv', ROOT / 'vision/dataset-v2/manifest.csv']
    evidence = ROOT / 'docs/evidence'
    for case, category in [('food-track', 'food'), ('medicine-track', 'medicine'),
                           ('tool-live', 'tool'), ('instrument-10', 'instrument')]:
        folder = evidence / ('p8-' + case)
        result = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
        if (not result['settled_in_window'] or result['class'] != category
                or result['outcome'] != 'aligned and stopped'
                or not all(abs(result[k] - goal) <= result['tolerance']
                           for k, goal in zip(('x', 'y'), result['goal'], strict=True))
                or 'Seal retained at lift completion' not in (folder / 'pickup.txt').read_text()):
            raise SystemExit(f'Incomplete run: {case}')
        artifacts.extend(folder / file for file in ('camera.mp4', 'result.json', 'alignment.csv',
                                                     'pickup.txt', 'lifted-pose.txt'))
    artifacts.extend(evidence / file for file in ('p1-p3/keyboard.mp4', 'p4/pickup.mp4',
                                                  'p8-tool-live/observer.mp4'))
    lines = [f'{digest(p)}  {p.relative_to(ROOT).as_posix()}' for p in sorted(artifacts)]
    if args.write:
        MANIFEST.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if MANIFEST.read_text(encoding='utf-8').splitlines() != lines:
        raise SystemExit('Artifact digest mismatch. Compare docs/SHA256SUMS against this checkout.')
    print(f'{len(lines)} artifacts verified, four recorded pickup cases checked')


if __name__ == '__main__':
    main()
