"""Run independent Gazebo trials from a frozen, pre-recorded schedule."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['compare', 'final', 'offset'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--mm', type=int, choices=[10, 20], default=20)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=1)
    parser.add_argument('--domain', type=int, default=31)
    args = parser.parse_args()
    if not 0 <= args.domain <= 89:
        parser.error('Choose a base domain between 0 and 89 for the 12 Linux test domains')
    cases = [(name, mm) for name in ('tool', 'instrument') for mm in (20, 10)] if (
        args.phase == 'compare') else [(name, args.mm) for name in ('food', 'medicine', 'tool', 'instrument')]
    if args.phase == 'offset':
        schedule = [(name, mm, 41, dy) for name, mm in cases for dy in (-.03, .03)]
    else:
        schedule = cases * 3
    random.Random(1214).shuffle(schedule)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'schedule.json').write_text(json.dumps(schedule, indent=2))

    def run(index, case):
        name, mm = case[:2]
        seed, dy = case[2:] or (7, 0)
        side = {'food': 1, 'medicine': -1}.get(name, 0)
        out = args.output / f'{index:02d}-{name}-{mm}'
        env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain + index),
                   FIELD_SEED=str(seed), START_Y_OFFSET=str(dy),
                   MEASURE_STOP='1', FAULT_DEMO='0', DEVICE='cuda:0')
        env.pop('TRACK_CONF', None)
        if side:
            env['TRACK_CONF'] = '0.07'
        start = time.monotonic()
        with out.with_suffix('.log').open('w') as log:
            result = subprocess.run(['bash', 'tools/check_side.sh', name, str(side),
                                     str(out), str(mm/1000)], env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
        info = dict(exit_code=result.returncode, elapsed=round(time.monotonic()-start, 2))
        out.with_suffix('.json').write_text(json.dumps(info))
        print(out.name, info, flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for index, case in enumerate(schedule, 1):
            if index == 2 and args.workers == 2:
                time.sleep(28)
            jobs.append(pool.submit(run, index, case))
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
