"""Verify exact joint-state coverage of LiDAR stamps in a real M1 trace."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    joints, scans = set(), set()
    with (args.trial / 'm1/observations.jsonl').open() as trace:
        for line in trace:
            row = json.loads(line)
            if row['event'] == 'joint':
                joints.add(row['stamp'])
            elif row['event'] == 'scan':
                scans.add(row['stamp'])
    if not joints:
        parser.exit(1, 'Wheel clock regression: no joint states\n')
    first, last = min(joints), max(joints)
    overlap = {stamp for stamp in scans if first <= stamp <= last}
    if len(overlap) < 20:
        parser.exit(1, f'Wheel clock regression: only {len(overlap)} overlapping scans\n')
    missing = sorted(overlap - joints)
    print(f'Exact joint stamps: {len(overlap) - len(missing)}/{len(overlap)}')
    if missing:
        parser.exit(1, f'Missing LiDAR stamps (ns), first 10: {missing[:10]}\n')


if __name__ == '__main__':
    main()
