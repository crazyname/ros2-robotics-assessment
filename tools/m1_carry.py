"""Stock P16 loaded and stowed return routes. No publishers or motion authority.

Uses the lift FK, rigid attachment bound and measured station correction from
P16's p16_geometry.py / p16_transport.py. The M1 turning reference is the
front axle. All public poses remain map-frame base_footprint poses.
"""
from dataclasses import dataclass, replace
from math import atan2, ceil, cos, dist, hypot, isfinite, pi, remainder, sin, tan
from os import getenv

import numpy as np

from m1_manipulation import CONTACT, LIFT, ZONES, tip
from m1_navigation import HULL, MAX_SPEED, MAX_TURN, RESERVE, TRACK_LIMIT, clip, require, wrap
from m1_passive_odom import FORWARD_PIVOT_M as PIVOT, TRACK_M
from p12_plan import MARGIN, walls_and_bars

# Farthest corner around a sealed .029 m pad, for any allowed rigid offset.
LOAD_RADIUS = hypot(.171, .171, .213)
BODY_RADIUS = hypot(.275, .170)
MAX_SAMPLE_M = .004
CONTACT_X, LIFT_X = (float(tip(q)[0][0]) for q in (CONTACT, LIFT))
TURN_RADIUS = max(PIVOT+BODY_RADIUS, LIFT_X-PIVOT+LOAD_RADIUS, hypot(.53-PIVOT, .055))
LOAD_TURN_RADIUS = TURN_RADIUS
# HULL encloses the chassis and STOW arm about base_footprint. Translate
# that bound to the front axle, the turning reference used by the tracker.
STOW_TURN_RADIUS = PIVOT + HULL
LOAD_DRIVE_SPEED, STOW_DRIVE_SPEED = .040, .045
RAIL_SLOW_M, RAIL_SPEED = .85, .020
RAIL_CENTER_LIMIT = .010
RAIL_HALF_X = .075/2 + .0004  # Physical bar including the stripe.
P3_LOAD_DRIVE = (.060, .050, .040, MAX_SPEED)
P3_STOW_DRIVE = (.075, .060, .045, MAX_SPEED)
P3_LOAD_TURN = (.048, .040, MAX_SPEED)
P3_STOW_TURN = (.055, .045, MAX_SPEED)
RETURN_STAGE_X = 4.065
YAW_SCALE = TRACK_M/.300


def _vector(values, n):
    require(isinstance(values, (tuple, list)) and len(values) == n and
            all(type(x) in (int, float) and isfinite(x) for x in values), 'carry_bad_vector')
    return tuple(values)


def _forward(pose, offset):
    x, y, h = pose
    return x+offset*cos(h), y+offset*sin(h)


def _base(front, yaw):
    return front[0]-PIVOT*cos(yaw), front[1]-PIVOT*sin(yaw), yaw


def reserve_for_speed(v_cap):
    return TRACK_LIMIT + v_cap * .5 + MARGIN + .010 + .010


def speed_profile():
    profile = getenv('M1_SPEED_PROFILE', 'p3')
    require(profile in ('baseline', 'p1', 'p2', 'p3'), 'invalid_m1_speed_profile')
    return profile


def _p3_band(rail_x, returning):
    # Limits refer to base_footprint, not the front axle or the arc center.
    return (rail_x-.50, rail_x+.50) if returning else (rail_x-.85, rail_x+.48)


def _overlaps_rail(pose, rail_x, returning):
    """Longitudinal overlap only. The wider speed band and XY sweep still apply."""
    x, _, h = pose
    if returning:
        return abs(x-rail_x) <= HULL+RAIL_HALF_X
    # Stock platform.xacro: the .55 x .24 body and the four wheels have
    # different extreme corners. Include the arm and the whole suspended disk.
    c, s = cos(h), abs(sin(h))
    body = max(.275*abs(c)+.12*s, .255*abs(c)+.17*s)
    rear = min(-body, LIFT_X*c-LOAD_RADIUS)
    front = max(body, LIFT_X*c+LOAD_RADIUS)
    return x+rear <= rail_x+RAIL_HALF_X and x+front >= rail_x-RAIL_HALF_X


def _p3_speeds(kind, returning):
    if kind == 'turn':
        return P3_STOW_TURN if returning else P3_LOAD_TURN
    require(kind in ('drive', 'arc'), 'carry_uncertified_speed')
    return P3_STOW_DRIVE if returning else P3_LOAD_DRIVE


def _p3_certify(leg, clearance, returning, rail_x, rail_gap):
    require(isfinite(clearance), 'carry_insufficient_sweep')
    gate = not returning and leg.kind == 'drive' and leg.start[0] <= rail_x <= leg.end[0]
    if gate:
        # The live gate veto requires clearance of the full HULL disk for
        # every accepted centerline pose, not just the ideal center (y=0).
        # Keep the original scan stop budget and certify for the full 10 mm
        # tracking allowance. At .85 m both .050 and .040 would otherwise
        # reject legal poses at the gate; fall back to stock .030.
        clearance = min(clearance, rail_gap/2-HULL)
    for cap in _p3_speeds(leg.kind, returning):
        reserve = reserve_for_speed(cap)
        if clearance > reserve and (not gate or RAIL_CENTER_LIMIT+HULL+reserve < rail_gap/2):
            return replace(leg, v_cap=cap, minimum_gap_m=clearance)
    raise ValueError('carry_insufficient_sweep')


@dataclass(frozen=True)
class Segment:
    kind: str
    start: tuple
    end: tuple
    v_cap: float = MAX_SPEED
    minimum_gap_m: float | None = None
    # Front-axle polar coordinates. Angles are unwrapped, positive CCW.
    center: tuple | None = None
    radius: float | None = None
    start_angle: float | None = None
    end_angle: float | None = None
    direction: int = 0

    def arc_point(self, angle):
        return self.center[0]+self.radius*cos(angle), self.center[1]+self.radius*sin(angle)

    def arc_projection(self, p):
        """Signed distance left to travel, lateral error, finite gap and tangent."""
        x, y = p[0]-self.center[0], p[1]-self.center[1]
        mid = (self.start_angle+self.end_angle)/2
        angle = mid+wrap(atan2(y, x)-mid)
        nearest = mid+clip(angle-mid, abs(self.end_angle-self.start_angle)/2)
        left = self.direction*self.radius*(self.end_angle-angle)
        cross = self.direction*(self.radius-hypot(x, y))
        return left, cross, dist(p, self.arc_point(nearest)), nearest+self.direction*pi/2

    def valid_arc(self):
        if (self.direction not in (-1, 1) or self.center is None or len(self.center) != 2
                or not all(type(x) in (float, int) and isfinite(x) for x in
                           (*self.center, self.radius, self.start_angle, self.end_angle))
                or self.radius <= 0. or not 0. < self.direction*(self.end_angle-self.start_angle) < pi):
            return False
        return all(dist(_forward(pose, PIVOT), self.arc_point(angle)) < 1e-9 and
                   abs(wrap(pose[2]-angle-self.direction*pi/2)) < 1e-9
                   for pose, angle in ((self.start, self.start_angle), (self.end, self.end_angle)))

    def outside_rail(self, rail_x, turn_radius):
        # Even the full circle, with tracking error and the entire footprint,
        # must stay out of the protected band.
        return abs(self.center[0]-rail_x) > RAIL_SLOW_M+self.radius+turn_radius+TRACK_LIMIT

    def outside_p3_band(self, rail_x, returning):
        # The finite base arc has x = cx + R cos(theta) + direction*PIVOT sin(theta).
        # Check both ends and any interior extremum. _sweep separately covers
        # the complete body, arm and payload against the actual obstacles.
        lo, hi = sorted((self.start_angle, self.end_angle))
        phase = atan2(self.direction*PIVOT, self.radius)
        k = ceil((lo-phase)/pi)
        xs = [self.start[0], self.end[0]]
        if phase+k*pi <= hi:
            xs.append(self.center[0]+(-1)**k*hypot(self.radius, PIVOT))
        west, east = _p3_band(rail_x, returning)
        return max(xs) < west-TRACK_LIMIT or min(xs) > east+TRACK_LIMIT


@dataclass(frozen=True)
class CarryPlan:
    category: str
    segments: tuple
    minimum_gap_m: float
    rail_gap_m: float
    rail_x: float
    returning: bool = False
    motion_authorized: bool = False
    speed_profile: str = 'baseline'
    arc_rejections: tuple = ()

    @property
    def poses(self):
        return (self.segments[0].start, *(s.end for s in self.segments))

    @property
    def goal(self):
        return self.segments[-1].end

    @property
    def turn_radius(self):
        return STOW_TURN_RADIUS if self.returning and self.speed_profile in ('p1', 'p2', 'p3') else TURN_RADIUS

    @property
    def rail_band(self):
        if self.speed_profile == 'p3':
            return _p3_band(self.rail_x, self.returning)
        return self.rail_x-RAIL_SLOW_M, self.rail_x+RAIL_SLOW_M

    def certified_speed(self, segment):
        leg = self.segments[segment]
        cap = leg.v_cap
        if self.speed_profile == 'p3':
            if leg.kind == 'arc':
                require(leg.valid_arc() and leg.outside_p3_band(self.rail_x, self.returning),
                        'carry_invalid_arc')
            require(cap in _p3_speeds(leg.kind, self.returning)
                    and leg.minimum_gap_m is not None and isfinite(leg.minimum_gap_m)
                    and leg.minimum_gap_m > reserve_for_speed(cap), 'carry_uncertified_speed')
            if not self.returning and leg.kind == 'drive' and leg.start[0] <= self.rail_x <= leg.end[0]:
                require(RAIL_CENTER_LIMIT+HULL+reserve_for_speed(cap) < self.rail_gap_m/2,
                        'carry_uncertified_speed')
            return cap
        target = STOW_DRIVE_SPEED if self.returning else LOAD_DRIVE_SPEED
        if leg.kind == 'arc':
            require(self.speed_profile == 'p2' and leg.valid_arc()
                    and leg.outside_rail(self.rail_x, self.turn_radius), 'carry_invalid_arc')
        require((leg.kind in ('turn', 'drive') and cap == MAX_SPEED) or
                (self.speed_profile in ('p1', 'p2') and leg.kind in ('drive', 'arc') and cap == target
                 and leg.minimum_gap_m is not None and isfinite(leg.minimum_gap_m)
                 and leg.minimum_gap_m > reserve_for_speed(cap)),
                'carry_uncertified_speed')
        return cap

    def continuous(self, index):
        if self.speed_profile not in ('p2', 'p3') or index+1 >= len(self.segments):
            return False
        a, b = self.segments[index:index+2]
        if ({a.kind, b.kind} != {'drive', 'arc'} or a.end != b.start
                or (self.speed_profile == 'p2' and a.v_cap != b.v_cap)):
            return False
        drive = a if a.kind == 'drive' else b
        x, y, h = drive.start
        dx, dy = drive.end[0]-x, drive.end[1]-y
        return (drive.end[2] == h and dx*cos(h)+dy*sin(h) > 0.
                and abs(dy*cos(h)-dx*sin(h)) < 1e-9)


def _obstacles(cfg, gap, removed_y, placed):
    # All solids count in XY even though the lidar can miss low rails. Include
    # the extra .4 mm radius of the rail stripes in training_sim.field.
    for name, (x, y), (w, h), _ in walls_and_bars(cfg, gap):
        yield x, y, w/2+(.0004 if name.startswith('bar_') else 0.), h/2
    for i, x in enumerate(cfg['storage_rows']):
        for y in cfg['storage_columns']:
            # Only the observed pickup removes one obstacle. A delivered
            # category is not evidence that any particular bay is now empty.
            if i or y != removed_y:
                yield x, y, .10, .10
    # A previously verified whole-box placement can occupy any part of its zone.
    for key, y in zip(cfg['zone_order'], cfg['zone_columns'], strict=True):
        if key in placed:
            yield cfg['zone_x'], y, .15, .15


def _clearance(samples, obstacles, returning):
    """Lower bounds for a level base with the measured arm in LIFT or STOW."""
    x, y, h = samples.T
    c, s = np.cos(h), np.sin(h)
    ac, abs_s = abs(c), abs(s)
    # The entire route remains inside the room. Do not use the open apron.
    free = np.full_like(x, np.inf)
    for cx, cy, w, d in obstacles:
        dx, dy = x-cx, y-cy

        def gap(offset, half_x, half_y):
            a = abs(dx+offset*c)-w-half_x*ac-half_y*abs_s
            b = abs(dy+offset*s)-d-half_x*abs_s-half_y*ac
            return np.hypot(np.maximum(a, 0.), np.maximum(b, 0.))

        # Both the disk and rotated AABB enclose the chassis. Either gives
        # a lower bound, so use the tighter one at each pose.
        center = gap(0., 0., 0.)
        if returning:
            # STOW tucks the arm beside the shoulder (x=.227, radial <=.179,
            # transverse <=.031). Include wheels and .015 rad base tilt.
            empty = np.maximum(gap(0., .29, .22), center-HULL)
            free = np.minimum(free, empty)
        else:
            body = np.maximum(gap(0., .275, .17), center-BODY_RADIUS)
            arm = gap(.35, .18, .055)
            box = gap(LIFT_X, 0., 0.)-LOAD_RADIUS
            free = np.minimum(free, np.minimum(body, np.minimum(arm, box)))
    return free


def _sweep(segments, obstacles, returning, turn_radius=TURN_RADIUS):
    samples, debits, offsets = [], [], [0]
    for leg in segments:
        a, b = leg.start, leg.end
        pa, pb = _forward(a, PIVOT), _forward(b, PIVOT)
        # Bound translation plus rotation of any point between samples.
        delta = wrap(b[2]-a[2])
        if leg.kind == 'arc':
            require(leg.valid_arc(), 'carry_invalid_arc')
            delta = leg.end_angle-leg.start_angle
            span = (leg.radius+turn_radius)*abs(delta)
        else:
            span = dist(pa, pb)+turn_radius*abs(delta)
        n = max(1, ceil(span/MAX_SAMPLE_M))
        yaw = np.linspace(a[2], a[2]+delta, n+1)
        if leg.kind == 'arc':
            theta = np.linspace(leg.start_angle, leg.end_angle, n+1)
            x = leg.center[0]+leg.radius*np.cos(theta)
            y = leg.center[1]+leg.radius*np.sin(theta)
        else:
            x, y = np.linspace(pa, pb, n+1).T
        samples.append(np.column_stack((x-PIVOT*np.cos(yaw), y-PIVOT*np.sin(yaw), yaw)))
        debits.append(np.full(n+1, span/(2*n)))
        offsets.append(offsets[-1]+n+1)
    free = _clearance(np.vstack(samples), obstacles, returning)
    free -= np.concatenate(debits)
    return tuple(float(np.min(free[a:b])) for a, b in zip(offsets, offsets[1:]))


def _smooth(legs, obstacles, returning, turn_radius, rail_x, *, p3_gap=None):
    """Replace a P1 pivot only after certifying both trims and the full bend."""
    rejected = []
    target = STOW_DRIVE_SPEED if returning else LOAD_DRIVE_SPEED
    p3 = p3_gap is not None
    west, east = _p3_band(rail_x, returning)
    for i in range(1, len(legs)-1):
        before, pivot, after = legs[i-1:i+2]
        if (before.kind, pivot.kind, after.kind) != ('drive', 'turn', 'drive'):
            continue
        corner = _forward(pivot.start, PIVOT)
        protected = west <= corner[0] <= east if p3 else abs(corner[0]-rail_x) <= RAIL_SLOW_M
        if protected:
            rejected.append((i, 'rail_band'))
            continue
        if not p3 and (before.v_cap != target or after.v_cap != target):
            rejected.append((i, 'adjacent_clearance'))
            continue
        h0, h1 = pivot.start[2], pivot.end[2]
        delta = wrap(h1-h0)
        # Leave room on both straights for preview, braking and terminal proof.
        room = min(dist(before.start, before.end), dist(after.start, after.end))-.050
        if not .05 <= abs(delta) < pi or room <= 0.:
            rejected.append((i, 'tangent_geometry'))
            continue
        slope = tan(abs(delta)/2)
        # A wider STOW bend cuts toward the occupied first storage row.
        radius = min(.20 if returning else .32, room/slope)
        if radius < .20:
            rejected.append((i, 'short_tangent'))
            continue
        direction = 1 if delta > 0 else -1
        entry = _forward(pivot.start, PIVOT-radius*slope)
        exit_point = _forward(pivot.end, PIVOT+radius*slope)
        angle = h0-direction*pi/2
        center = entry[0]-radius*cos(angle), entry[1]-radius*sin(angle)
        arc = Segment('arc', _base(entry, h0), _base(exit_point, h1), target,
                      center=center, radius=radius, start_angle=angle,
                      end_angle=angle+delta, direction=direction)
        if not arc.valid_arc() or not (arc.outside_p3_band(rail_x, returning) if p3
                                       else arc.outside_rail(rail_x, turn_radius)):
            rejected.append((i, 'arc_geometry_or_rail'))
            continue
        candidate = (replace(before, end=arc.start), arc, replace(after, start=arc.end))
        gaps = _sweep(candidate, obstacles, returning, turn_radius)
        threshold = RESERVE if p3 else reserve_for_speed(target)
        if not all(isfinite(g) and g > threshold for g in gaps):
            rejected.append((i, 'insufficient_sweep'))
            continue
        if p3:
            legs[i-1:i+2] = [_p3_certify(leg, g, returning, rail_x, p3_gap)
                              for leg, g in zip(candidate, gaps, strict=True)]
        else:
            legs[i-1:i+2] = [replace(leg, minimum_gap_m=g)
                             for leg, g in zip(candidate, gaps, strict=True)]
    return tuple(rejected)


def _plan(cfg, gap, category, start, points, goal, placed, removed_y=None, *, searching=False):
    returning = removed_y is None
    profile = speed_profile()
    names = set(ZONES)
    placed = tuple(placed)
    require(category in names and (searching or (category in placed) == returning)
            and set(placed) <= names and len(set(placed)) == len(placed),
            'carry_category_or_placed')
    gap = cfg['bar_gap'] if gap is None else gap
    require(type(gap) in (int, float) and .85 <= gap <= 1.05 and
            (cfg['length'], cfg['width'], cfg['bar_x'], cfg['zone_x']) == (6., 4., 3.6, 4.85) and
            (cfg['box_size'], cfg['zone_size']) == (.2, .3) and
            list(cfg['storage_rows']) == [1.3, 2.3] and
            sorted(cfg['storage_columns']) == [-1.5, -.5, .5, 1.5] and
            len(cfg['zone_order']) == 4 and
            dict(zip(cfg['zone_order'], cfg['zone_columns'], strict=True)) == ZONES,
            'carry_unsupported_map')
    legs = []
    pose, front = start, _forward(start, PIVOT)
    for point in (*points, _forward(goal, PIVOT)):
        heading = atan2(point[1]-front[1], point[0]-front[0])
        turn = _base(front, heading)
        end = _base(point, heading)
        if abs(wrap(heading-pose[2])) > 1e-12:
            legs.append(Segment('turn', pose, turn))
        legs.append(Segment('drive', turn, end))
        front, pose = point, end
    if abs(wrap(pose[2]-goal[2])) > 1e-12:
        legs.append(Segment('turn', pose, goal))
    radius = STOW_TURN_RADIUS if returning and profile in ('p1', 'p2', 'p3') else TURN_RADIUS
    obstacles = tuple(_obstacles(cfg, gap, removed_y, placed))
    minima = _sweep(legs, obstacles, returning, radius)
    minimum = min(minima)
    require(minimum > RESERVE, 'carry_insufficient_sweep')
    target = STOW_DRIVE_SPEED if returning else LOAD_DRIVE_SPEED
    rail_x = cfg['bar_x']
    certified = []
    for leg, clearance in zip(legs, minima, strict=True):
        if profile == 'p3':
            certified.append(_p3_certify(leg, clearance, returning, rail_x, gap))
            continue
        open_drive = leg.kind == 'drive' and any(
            not rail_x-RAIL_SLOW_M <= pose[0] <= rail_x+RAIL_SLOW_M for pose in (leg.start, leg.end)
        )
        qualifies = profile in ('p1', 'p2') and open_drive and clearance > reserve_for_speed(target)
        cap = target if qualifies else MAX_SPEED
        certified.append(replace(leg, v_cap=cap, minimum_gap_m=clearance))
    rejected = ()
    if profile in ('p2', 'p3'):
        rejected = _smooth(certified, obstacles, returning, radius, rail_x,
                           p3_gap=gap if profile == 'p3' else None)
        minimum = min(leg.minimum_gap_m for leg in certified)
    return CarryPlan(category, tuple(certified), minimum, gap, rail_x, returning,
                     speed_profile=profile, arc_rejections=rejected)


def plan_carry(cfg, category, start, attachment, *, placed=(), gap=None):
    """Plan after verified pickup and lift. Reject unsupported scenes and seals.

    attachment = (box_dx, box_dy, vertical_gap, box_yaw) relative to the tip,
    resolved in base axes. placed lists previously verified whole-box zones.
    Support height, actual seal and settled placement require separate feedback.
    """
    start = _vector(start, 3)
    dx, dy, vertical, box_yaw = _vector(attachment, 4)
    require(category in ZONES, 'carry_unknown_category')
    zone_y = ZONES[category]
    x, y, yaw = start
    require(abs(dx)+abs(dy) <= .071 and .001 <= vertical <= .013, 'carry_attachment_outside_seal')
    tip_x, tip_y = _forward(start, CONTACT_X+dx)
    observed = tip_x-dy*sin(yaw), tip_y+dy*cos(yaw)
    bays = [cy for cy in cfg['storage_columns'] if dist(observed, (1.3, cy)) <= .015]
    require(len(bays) == 1, 'carry_load_mismatch')
    source_y = bays[0]
    require(dist((x, y), (.855, source_y)) <= .025 and abs(yaw) <= .05, 'carry_wrong_pickup')
    require(abs(remainder(box_yaw, pi/2)) <= .05 and
            .15-.10*(abs(cos(box_yaw))+abs(sin(box_yaw))) > .010, 'carry_no_zone_margin')
    goal = (cfg['zone_x']-CONTACT_X-dx, zone_y-dy, 0.)
    points = []
    if abs(source_y) > 1.:
        # Clear the upper/lower wall before tightening the bend. Carry between
        # the far boxes first and enter the centerline upstream of both rails.
        side = 1 if source_y > 0 else -1
        points.extend(((1.25, side*1.39), (1.65, side), (2.90, side), (2.90, 0.)))
    else:
        points.append((1.65, 0.))
    # The rear has passed the rail at the first turn. Reserve room below the
    # side wall for the second turn and compensate the measured seal offset.
    side = 1 if zone_y > 0 else -1
    points.extend(((4.115, 0.), (4.22, goal[1]-side*.045)))
    return _plan(cfg, gap, category, start, points, goal, placed, source_y)


def plan_return(cfg, category, view_y, start, *, placed, gap=None):
    """Empty, forward-only return from a verified STOW staging pose.

    view_y identifies an unlabeled observation bay. The released box is
    already settled, and withdrawal from contact is a separate maneuver.
    Planning from the contact base pose would sweep through the just-placed
    box. Never use the staging coordinates as a substitute for observation.
    """
    start = _vector(start, 3)
    require(category in ZONES and view_y in cfg['storage_columns'], 'return_unknown_station')
    require(abs(start[0]-RETURN_STAGE_X) <= .010 and abs(start[1]-ZONES[category]) <= .025
            and abs(start[2]) <= .025, 'return_requires_stowed_departure')
    points = ((4.12, 0.), (.64, 0.), (.64, view_y))
    return _plan(cfg, gap, category, start, points, (.58, view_y, 0.), placed)


def plan_search_transit(cfg, category, start, target_y, *, placed=(), gap=None):
    """Empty, stowed transit along the west observation aisle between unlabeled bays."""
    start = _vector(start, 3)
    require(category in ZONES and isfinite(target_y) and -1.55 <= target_y <= 1.55,
            'search_transit_invalid_target')
    require(.54 <= start[0] <= .62 and -1.55 <= start[1] <= 1.55 and abs(start[2]) <= .05,
            'search_transit_invalid_start')
    return _plan(cfg, gap, category, start, (), (.58, target_y, 0.), placed, searching=True)


@dataclass(frozen=True)
class CarryAdvice:
    segment: int
    crossed: bool
    v: float = 0.
    w: float = 0.
    request_stop: bool = False
    arrived: bool = False
    motion_authorized: bool = False


def _path_error(leg, p, h, radius):
    if leg.kind == 'arc':
        remaining, cross, gap, tangent = leg.arc_projection(p)
    else:
        a, b = _forward(leg.start, PIVOT), _forward(leg.end, PIVOT)
        tangent = leg.end[2]
        c, s = cos(tangent), sin(tangent)
        remaining = (b[0]-p[0])*c+(b[1]-p[1])*s
        cross = (p[1]-a[1])*c-(p[0]-a[0])*s
        gap = hypot(cross, max(0., -remaining, remaining-dist(a, b)))
    yaw_error = wrap(tangent-h)
    require(gap <= .010 and abs(yaw_error) <= .010 and
            gap+radius*abs(yaw_error) <= TRACK_LIMIT, 'carry_'+leg.kind+'_deviation')
    return remaining, cross, yaw_error


def _bend_speed(arc, turn_radius):
    # Respect both the swept budget and the actuator's angular limit.
    return min(arc.v_cap*arc.radius/(arc.radius+turn_radius*YAW_SCALE),
               MAX_TURN*arc.radius/YAW_SCALE)


class CarryTracker:
    """Consume fresh localization once per stamp. A fault ends this attempt.

    The owner must enforce source identity, freshness/watchdog, attachment,
    joint hold, tilt and obstacle vetoes before applying any advice. stopped
    means independently confirmed wheel stop and withdrawal of authority.
    """
    def __init__(self, plan, *, require_crossing=True):
        require(plan.minimum_gap_m > RESERVE, 'carry_unqualified_plan')
        self.plan = plan
        self.speed_caps = tuple(plan.certified_speed(i) for i in range(len(plan.segments)))
        self.blend = tuple(plan.continuous(i) for i in range(len(plan.segments)))
        self.require_crossing = require_crossing
        self.segment = 0
        self.waiting = self.crossed = self.arrived = False
        self.last = self.fault = None
        self.progress = None
        self.speed = self.turn = 0.
        self.revoked = False

    def withdraw(self):
        if self.plan.speed_profile in ('p2', 'p3'):
            self.revoked = True
            self.speed = self.turn = 0.

    @property
    def v_cap(self):
        return self.speed_caps[self.segment]

    def command_limits(self, x, *, approach=False):
        """Return linear and swept-point speed limits for this leg."""
        cap = self.v_cap
        rail_x = self.plan.rail_x
        if self.plan.speed_profile == 'baseline':
            return (RAIL_SPEED if abs(x-rail_x) < RAIL_SLOW_M else cap), cap
        # Allow the existing slew limiter to slow down before entering the
        # rail band, with the same timeout and error allowance as the sweep.
        west, east = self.plan.rail_band
        brake = approach and (cap > MAX_SPEED or self.plan.speed_profile == 'p3')
        buffer = reserve_for_speed(cap)-MARGIN if brake else 0.
        if west-buffer <= x <= east+buffer:
            return RAIL_SPEED, MAX_SPEED
        return cap, cap

    def update(self, pose, stamp_ns, *, stopped):
        require(self.fault is None, self.fault)
        try:
            return self._step(_vector(pose, 3), stamp_ns, stopped)
        except ValueError as exc:
            self.fault = str(exc)
            raise

    def _step(self, pose, stamp, stopped):
        require(type(stamp) is int and stamp > 0 and type(stopped) is bool,
                'carry_bad_feedback')
        p = _forward(pose, PIVOT)
        h = pose[2]
        leg = self.plan.segments[self.segment]
        radius = self.plan.turn_radius
        linear_cap, sweep_cap = self.command_limits(pose[0], approach=True)
        dt = .1
        if self.last is None:
            require(stopped and dist(pose[:2], leg.start[:2]) <= .005 and
                    abs(wrap(h-leg.start[2])) <= .005, 'carry_unconfirmed_start')
        else:
            old, old_stamp = self.last
            limit = 1_000_000_000 if (stopped and not self.require_crossing) else 200_000_000
            require(0 < stamp-old_stamp <= limit, 'carry_feedback_gap')
            dt = min(.2, (stamp-old_stamp)*1e-9)
            require(dist(_forward(old, PIVOT), p) <= self.v_cap*dt+.002 and
                    abs(wrap(old[2]-h)) <= MAX_TURN*dt+.003, 'carry_pose_jump')
            crossed = (pose[0] <= self.plan.rail_x < old[0] if self.plan.returning
                       else old[0] < self.plan.rail_x <= pose[0])
            if crossed:
                require(leg.kind == 'drive' and max(abs(old[1]), abs(pose[1])) <= RAIL_CENTER_LIMIT and
                        abs(leg.end[2]) == (pi if self.plan.returning else 0.),
                        'carry_not_center_crossing')
                self.crossed = True
        self.last = pose, stamp
        if self.plan.speed_profile == 'p3' and _overlaps_rail(pose, self.plan.rail_x, self.plan.returning):
            require(leg.kind == 'drive' and abs(pose[1]) <= RAIL_CENTER_LIMIT
                    and abs(leg.end[2]) == (pi if self.plan.returning else 0.),
                    'carry_not_center_crossing')
        yaw_error = wrap(leg.end[2]-h)
        if leg.kind == 'turn':
            a = _forward(leg.start, PIVOT)
            delta = wrap(leg.end[2]-leg.start[2])
            actual = wrap(h-leg.start[2])
            overshoot = max(0., min(0., delta)-actual, actual-max(0., delta))
            require(dist(p, a) <= .010 and overshoot <= .010, 'carry_pivot_deviation')
            require(dist(p, a)+radius*overshoot <= TRACK_LIMIT, 'carry_turn_bound')
            v, w = 0., 1.8*yaw_error
        else:
            remaining, cross, yaw_error = _path_error(leg, p, h, radius)
            # Use the nearer sample to the tangent point. An unconditional
            # 8 mm lead would turn early by 40 mrad on a .20 m bend.
            if (self.blend[self.segment] and not self.waiting and not self.revoked
                    and -.008 <= remaining <= min(.008, .5*dt*self.speed)
                    and abs(cross) <= .008 and abs(yaw_error) <= .008):
                leg = self.plan.segments[self.segment+1]
                remaining, cross, yaw_error = _path_error(leg, p, h, radius)
                self.segment += 1
                self.progress = None
                # The scan for this tick was vetted on the outgoing leg. Use
                # both budgets until a fresh scan on the new leg permits more.
                linear_cap = min(linear_cap, self.v_cap)
                sweep_cap = min(sweep_cap, self.v_cap)
            flowing = self.blend[self.segment] and not self.waiting and not self.revoked
            if flowing and self.plan.speed_profile == 'p3' and remaining <= .030:
                # Brake before a lower cap, including the rotational component
                # on an arc exit. Never switch at the higher of two budgets.
                sweep_cap = min(sweep_cap, self.speed_caps[self.segment+1])
            v = linear_cap if flowing else min(linear_cap, 1.7*max(0., remaining))
            if leg.kind == 'arc':
                v = min(v, _bend_speed(leg, radius))
            elif flowing:
                # Preview the next curvature and enter at its feasible speed.
                bend = self.plan.segments[self.segment+1]
                v = min(v, _bend_speed(bend, radius)+3.*max(0., remaining-.008))
            correction = clip(8.*cross, .005 if flowing else min(.008, .20*max(0., remaining)))
            w = 3.*(yaw_error-correction)
            if leg.kind == 'arc':
                w += leg.direction*v/leg.radius
        # Enter the P3 stop proof slightly inside the existing limits. Small
        # changes between stationary fixes must still pass the original bounds.
        entering = self.plan.speed_profile == 'p3' and not self.waiting
        yaw_limit = .002 if entering else .003
        reached = dist(pose[:2], leg.end[:2]) <= .005 and abs(wrap(leg.end[2]-h)) <= yaw_limit
        if leg.kind != 'turn':
            reached = reached and not flowing and dist(p, _forward(leg.end, PIVOT)) <= .0035
            if entering:
                reached = reached and remaining <= .0025
            if (self.plan.speed_profile == 'p3' and not self.plan.returning
                    and leg.start[0] < self.plan.rail_x < leg.end[0]):
                # Do not stop 3.5 mm early at the 4.115 m pivot. Even the
                # rearmost rotating corner must clear the stripe before yaw.
                clear = self.plan.rail_x+RAIL_HALF_X+hypot(PIVOT+.275, .12)
                reached = reached and p[0] > clear+(.001 if entering else 0.)
        require(not self.waiting or reached, 'carry_stop_drift')
        require(not self.arrived or stopped, 'carry_lost_final_stop')
        if self.revoked:
            if stopped:
                self.revoked = False
            return CarryAdvice(self.segment, self.crossed, request_stop=True)
        if reached:
            self.speed = self.turn = 0.
            self.progress = None
            if self.waiting and stopped:
                if self.segment+1 == len(self.plan.segments):
                    require(not self.require_crossing or self.crossed, 'carry_missing_crossing')
                    self.arrived = True
                else:
                    self.segment += 1
                    self.waiting = False
            else:
                self.waiting = True
            return CarryAdvice(self.segment, self.crossed, request_stop=True, arrived=self.arrived)
        if leg.kind != 'turn':
            require(remaining > 0., 'carry_missed_stop')
        # Repeated stationary updates (including an early stop notification)
        # neither complete a leg nor indefinitely renew a stalled maneuver.
        left = abs(yaw_error)*radius if leg.kind == 'turn' else remaining
        if self.progress is None or self.progress[0]-left >= .001:
            self.progress = left, stamp
        require(stamp-self.progress[1] < 1_000_000_000, 'carry_stalled')
        # Apply the certified stopping speed to the entire moving envelope.
        w = w*TRACK_M/.300
        if self.plan.speed_profile == 'p3' and leg.kind == 'arc':
            # Clipping yaw alone would flatten the bend at the .075 tier.
            scale = min(MAX_TURN/max(MAX_TURN, abs(w)),
                        sweep_cap/max(sweep_cap, v+radius*abs(w)))
        else:
            w = clip(w, MAX_TURN)
            scale = sweep_cap/max(sweep_cap, v+radius*abs(w))
        dt = min(dt, .1)
        dv, dw = scale*v-self.speed, scale*w-self.turn
        slew = max(1., abs(dv)/(.24*dt), abs(dw)/(1.6*dt))
        self.speed += dv/slew
        self.turn += dw/slew
        if self.plan.speed_profile in ('p1', 'p2', 'p3'):
            # Hard limits at the rail boundary even after a localization jump.
            linear_cap, sweep_cap = self.command_limits(pose[0])
            self.speed = min(self.speed, linear_cap)
            self.turn = clip(self.turn, min(MAX_TURN, (sweep_cap-self.speed)/radius))
        return CarryAdvice(self.segment, self.crossed, self.speed, self.turn)
