"""Offline first-bay arc search using stock guidance and predicted wall support.

The 10 Hz rollout assumes perfect updates and the calibrated forward pivot.
It does not establish fresh localization, actual tracking, or motion authority.
"""
import argparse
from dataclasses import dataclass
import json
from math import cos, dist, sin

import numpy as np

import m1_front_rack_advisory as rack
from m1_navigation import RESERVE, calibration_center, clip, require, swept_clearance
from p12_plan import Grid, config

DT = .1
MIN_COLUMNS = 8
SUPPORT_TIE = 2  # Preference among already qualified predictions, not a gate tolerance.
PHASES = ('entrance', 'first_arc', 'middle', 'second_arc', 'east_stop')


def _alternative(grid, stock, turn_x, angle):
    """Delay the first bend. Keep both signed curvatures and the same east stop."""
    front = [*stock.front[:2], (turn_x, 0., 0.)]
    side = 1 if stock.view[1] > 0 else -1
    front.extend(rack._arc(front[-1], side*angle, rack.ARC_RADIUS_M))
    middle = len(front)-1
    x, y, yaw = front[-1]
    fx, fy, heading = stock.front[-1]
    run = (fy-y+side*rack.ARC_RADIUS_M*(cos(yaw)-1.))/sin(yaw)
    if run <= 2*rack.MIDDLE_BUFFER_M:
        return None
    front.append((x+run*cos(yaw), y+run*sin(yaw), yaw))
    front.extend(rack._arc(front[-1], heading, rack.ARC_RADIUS_M))
    if not (.020 <= fx-front[-1][0] <= .090 and abs(front[-1][1]-fy) <= 1e-9):
        return None
    front.append(stock.front[-1])
    center = tuple((x-rack.FRONT_PIVOT_M*cos(h), y-rack.FRONT_PIVOT_M*sin(h))
                   for x, y, h in front)
    # Only the endpoints can reuse the original grid reachability witness.
    # Recompute the continuous disk bounds over every new center segment.
    require((center[0], center[-1]) == (stock.center[0], stock.center[-1]),
            'rack_search_endpoint_changed')
    length = sum(dist(a, b) for a, b in zip(center, center[1:]))
    swept = swept_clearance(grid, center)
    tail = swept_clearance(grid, center[2:])-rack.REAR_SAGITTA_DEBIT_M
    if not (length < rack.MAX_CENTER_LENGTH_M and swept > RESERVE and tail > rack.TAIL_RESERVE_M):
        return None
    return rack.FrontRackPlan(stock.view, tuple(front), center, stock.grid_path,
                              middle, swept, tail, length)


def _rollout(plan, start):
    """Run the existing adviser, center guards, 10 Hz slew and speed caps."""
    guide = rack.FrontRackAdvisory(plan)
    speed = turn = 0.
    pose = tuple(start)
    poses, segments = [], []
    for _ in range(round(120/DT)):
        poses.append(pose)
        advice = guide.advice(pose, speed)
        segments.append(advice.front_segment)
        if advice.arrived:
            boundaries = (2, plan.middle, plan.middle+1, len(plan.front)-2)
            phases = np.searchsorted(boundaries, segments, side='right')
            require(len(np.unique(phases)) == len(PHASES), 'rack_search_missing_phase')
            return np.asarray(poses), phases
        speed += clip(advice.v_ceiling_m_s-speed, .24*DT)
        turn += clip(advice.w_request_rad_s-turn, 1.6*DT)
        speed, turn = guide.cap_twist(advice, speed, turn)
        pose = calibration_center(pose, speed, turn, DT)
    raise ValueError('rack_search_rollout_timeout')


@dataclass(frozen=True)
class Forecast:
    plan: rack.FrontRackPlan
    poses: np.ndarray
    phases: np.ndarray
    counts: np.ndarray

    @property
    def weak_runs(self):
        """Inclusive index ranges. One missing scan already matters at 10 Hz."""
        weak = np.min(self.counts, axis=1) < MIN_COLUMNS
        edges = np.flatnonzero(np.diff(np.r_[False, weak, False]))
        return [(int(a), int(b)-1) for a, b in edges.reshape(-1, 2)]

    @property
    def phase_minima(self):
        return np.array([self.counts[self.phases == i].min(axis=0) for i in range(len(PHASES))])

    def report(self, trace):
        plan = self.plan
        out = dict(turn_x_m=plan.front[2][0], middle_yaw_rad=plan.front[plan.middle][2],
                   east_connector_m=plan.front[-1][0]-plan.front[-2][0],
                   length_m=plan.length_m, whole_clearance_m=plan.whole_clearance_m,
                   turn_clearance_m=plan.turn_clearance_m, samples=len(self.poses),
                   min_columns_xy=self.counts.min(axis=0).tolist(),
                   phase_min_columns_xy=dict(zip(PHASES, self.phase_minima.tolist())),
                   weak_runs_inclusive=self.weak_runs)
        if trace:
            out.update(center_xy=plan.center, front_xyyaw=plan.front,
                       base_xyyaw=self.poses.tolist(), columns_xy=self.counts.tolist(),
                       phase_indices=self.phases.tolist())
        return out


@dataclass(frozen=True)
class Search:
    baseline: Forecast
    candidate: Forecast | None
    evaluated: int
    best_min_columns: int | None


def search_first_rack(grid, cfg, start, visibility, *, left=False):
    """Raise the worst support without moving a blind spot to another phase."""
    stock = rack.propose_first_rack(grid, cfg, start, left=left)

    def score(plan, poses, phases):
        counts = np.asarray(visibility.counts(poses))
        require(counts.shape == (len(poses), 2) and np.issubdtype(counts.dtype, np.integer)
                and (counts >= 0).all() and (counts.sum(axis=1) <= 358).all(),
                'bad_rack_support_counts')
        return Forecast(plan, poses, phases, counts)

    baseline = score(stock, *_rollout(stock, start))
    improving = []
    evaluated = 0
    # Delaying a bend gives the rear lidar more parallax past the entrance.
    # Increase the turn only as needed to recover the east connector.
    for i in range(1, 13):
        turn_x = rack.FRONT_TURN_X_M+i*.005
        for j in range(6):
            plan = _alternative(grid, stock, turn_x, rack.ARC_HEADING_RAD+j*.02)
            if plan is None:
                continue
            try:
                poses, phases = _rollout(plan, start)
            except ValueError:
                # The unmodified tracker can veto even a clear center path.
                continue
            trial = score(plan, poses, phases)
            evaluated += 1
            minimum = trial.counts.min()
            if minimum >= MIN_COLUMNS and minimum > baseline.counts.min():
                improving.append(trial)
            break
    if not improving:
        return Search(baseline, None, evaluated, None)
    # Keep path-length headroom on near ties. Equal-angle alternatives have
    # identical center length up to floating-point roundoff.
    best = int(max(t.counts.min() for t in improving))
    shortlist = (t for t in improving if t.counts.min() >= best-SUPPORT_TIE)
    chosen = min(shortlist, key=lambda t: (round(t.plan.length_m, 9), -int(t.counts.min())))
    return Search(baseline, chosen, evaluated, best)


if __name__ == '__main__':
    from m1_wall_visibility import WallVisibility

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trace', action='store_true', help='include both paths and all predicted samples')
    args = cli.parse_args()
    cfg = config()
    result = search_first_rack(Grid(cfg, cfg['bar_gap']), cfg,
                               (*cfg['start_center'], 0.), WallVisibility(cfg))
    print(json.dumps(dict(scope='offline_first_rack_prediction', authorizes_motion=False,
                          dt_s=DT, minimum_per_axis=MIN_COLUMNS, alternatives=result.evaluated,
                          best_min_columns=result.best_min_columns, shorter_within_columns=SUPPORT_TIE,
                          baseline=result.baseline.report(args.trace),
                          candidate=result.candidate.report(args.trace) if result.candidate else None),
                     allow_nan=False))
