"""P12 static, empty/stowed, map-frame A* experiment. No simulator or control IO."""
import argparse
import heapq
import json
from math import ceil, dist, hypot, isfinite, sqrt
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import yaml

SIM = Path(__file__).resolve().parents[1] / 'src/training_sim'
sys.path.insert(0, str(SIM))
from training_sim.field import walls_and_bars  # noqa: E402

RES = .02
RADIUS = hypot(.275, .170)  # body half length, wheel centres + half width
MARGIN = .020
HALF_DIAGONAL = RES / sqrt(2)
GAPS = (.85, 1., 1.05)
STEPS = [(dx, dy, hypot(dx, dy)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
         if dx or dy]


def config():
    return yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))


def obstacles(cfg, gap):
    """Static design rectangles only. No live poses, labels or object state."""
    if not .85 <= gap <= 1.05:
        raise ValueError('bar gap outside field specification')
    for _, (x, y), (w, h), _ in walls_and_bars(cfg, gap):
        yield x, y, w, h
    for x in cfg['storage_rows']:
        for y in cfg['storage_columns']:
            yield x, y, cfg['box_size'], cfg['box_size']
    # Limit the open entrance to its marked strip, as in field.write_map().
    length, width = cfg['start_length'], cfg['width']
    strip = (width - cfg['start_width']) / 2
    for sign in (-1, 1):
        yield -length / 2, sign * (width - strip) / 2, length, strip


class Grid:
    def __init__(self, cfg, gap, extra=()):
        self.x0, self.y0 = -cfg['start_length'], -cfg['width'] / 2
        self.x1, self.y1 = cfg['length'], -self.y0
        self.rects = [*obstacles(cfg, gap), *extra]
        for x, y, w, h in self.rects:
            if not all(map(isfinite, (x, y, w, h))) or min(w, h) <= 0:
                raise ValueError('invalid obstacle')
        self.nx = ceil((self.x1 - self.x0) / RES)
        self.ny = ceil((self.y1 - self.y0) / RES)
        x, y = np.arange(self.nx)[None, :], np.arange(self.ny)[:, None]
        clearance = self.clearance(*self.xy(x, y))
        # Every point of a straight neighbour edge is within RES/sqrt(2)
        # of an endpoint. Distance to a closed set is 1-Lipschitz.
        self.free = clearance > MARGIN + HALF_DIAGONAL

    def clearance(self, x, y):
        """Distance to nearest static solid minus the circumscribed disk radius."""
        d = np.minimum(np.minimum(x - self.x0, self.x1 - x),
                       np.minimum(y - self.y0, self.y1 - y))
        for cx, cy, w, h in self.rects:
            dx = np.maximum(abs(x - cx) - w / 2, 0.)
            dy = np.maximum(abs(y - cy) - h / 2, 0.)
            d = np.minimum(d, np.hypot(dx, dy))
        return d - RADIUS

    def xy(self, i, j):
        return self.x0 + (i + .5) * RES, self.y0 + (j + .5) * RES

    def cell(self, p):
        x, y = p
        if not (self.x0 <= x < self.x1 and self.y0 <= y < self.y1):
            return None
        i, j = int((x - self.x0) / RES), int((y - self.y0) / RES)
        if (i < self.nx and j < self.ny and self.free[j, i] and
                self.clearance(x, y) > MARGIN + HALF_DIAGONAL):
            return i, j
        return None

    def audit(self, path):
        """Conservative continuous clearance bound, including endpoint connectors."""
        points = np.asarray(path, dtype=float)
        x, y = points.T
        longest = np.hypot(np.diff(x), np.diff(y)).max(initial=0)
        bound = self.clearance(x, y).min() - longest / 2
        if not isfinite(bound) or longest > RES * sqrt(2) + 1e-12 or bound <= MARGIN:
            raise ValueError('discontinuous or unsafe path')
        return float(bound)

    def plan(self, start, goal, cancelled=lambda: False):
        """New search on each call. Failures never retain the previous path."""
        began = perf_counter()

        def result(status, path=()):
            return dict(frame='map', start=start, goal=goal, status=status,
                        path=path, search_ms=(perf_counter() - began) * 1000,
                        clearance_lower_bound_m=self.audit(path) if path else None)

        source, target = self.cell(start), self.cell(goal)
        if source is None or target is None:
            return result('invalid_start' if source is None else 'invalid_goal')
        frontier = [(dist(source, target), 0., source)]
        cost, parent = {source: 0.}, {source: None}
        while frontier:
            if cancelled():
                return result('cancelled')
            _, g, cell = heapq.heappop(frontier)
            if g > cost[cell]:
                continue
            if cell == target:
                reverse = []
                while cell is not None:
                    reverse.append(self.xy(*cell))
                    cell = parent[cell]
                if dist(start, goal) == 0:
                    return result('ok', [start])
                path = [start]
                for point in [*reversed(reverse), goal]:
                    if dist(path[-1], point) > 1e-12:
                        path.append(point)
                path[-1] = goal
                return result('ok', path)
            i, j = cell
            for di, dj, step in STEPS:
                x, y = adjacent = i + di, j + dj
                if not (0 <= x < self.nx and 0 <= y < self.ny and self.free[y, x]):
                    continue
                if di and dj and not (self.free[y, i] and self.free[j, x]):
                    continue
                new = g + step
                if new < cost.get(adjacent, float('inf')):
                    cost[adjacent], parent[adjacent] = new, cell
                    heapq.heappush(frontier, (new + dist(adjacent, target), new, adjacent))
        return result('unreachable')

    def save(self, prefix):
        # ROS trinary convention, PGM top scanline corresponds to highest y.
        header = f'P5\n{self.nx} {self.ny}\n255\n'.encode()
        pixels = np.flipud(self.free).astype(np.uint8) * 254
        image = prefix.with_suffix('.pgm')
        image.write_bytes(header + pixels.tobytes())
        prefix.with_suffix('.yaml').write_text(yaml.safe_dump(dict(
            image=image.name, resolution=RES, origin=[self.x0, self.y0, 0.],
            mode='trinary', negate=0, occupied_thresh=.65, free_thresh=.196)))


def experiment(out):
    cfg = config()
    start = tuple(cfg['start_center'])
    shelf = (cfg['storage_rows'][0] - .6, .5)
    zone = (cfg['zone_x'] - .5, cfg['zone_columns'][1])
    cases = [('observe', start, shelf, 'ok'), ('transfer', shelf, zone, 'ok'),
             ('return', zone, start, 'ok'), ('cargo', start, (1.3, .5), 'invalid_goal'),
             ('rail', start, (3.6, .7), 'invalid_goal'), ('wall', start, (6., 0.), 'invalid_goal')]
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for gap in GAPS:
        for mode, extra, requests in [
                ('normal', [], cases),
                ('blocked', [(3.1, 0., .1, cfg['width'])], [('transfer', shelf, zone, 'unreachable')])]:
            name = f'g{round(gap * 1000)}-{mode}'
            grid = Grid(cfg, gap, extra)
            grid.save(out / name)
            for label, a, b, expected in requests:
                row = grid.plan(a, b)
                records.append(dict(gap_m=gap, costmap=name, case=label, expected=expected,
                                    passed=row['status'] == expected, **row))
    summary = dict(scope='offline_static_only', radius_m=RADIUS, margin_m=MARGIN,
                   resolution_m=RES, records=records)
    (out / 'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    passed = sum(row['passed'] for row in records)
    print(f'{passed}/{len(records)} offline planning cases as expected')
    return passed == len(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New results directory')
    sys.exit(0 if experiment(parser.parse_args().output) else 1)
