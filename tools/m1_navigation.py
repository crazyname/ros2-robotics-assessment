"""Stock M1: map-frame entrance to a search viewpoint, not the object position.

Uses #16 Grid plus the segment/lookahead rule of #17 DifferentialTracker.
Scope: isolated default Gazebo world only. Static geometry and observed arm
posture are the positive envelope; lidar is a veto, not a clearance oracle.
"""
from dataclasses import dataclass
from math import atan2, ceil, cos, dist, hypot, isfinite, pi, sin

from p12_plan import Grid, MARGIN

# Fixed camera search viewpoint, with heading along the calibrated final leg.
# The requested item is not a waypoint; location and class come from RGB-D.
VIEW = (.579, .202, atan2(.192, .669))
STOW = (-1.57, -.6, 0., 0.)
MAX_SPEED, MAX_TURN = .03, .10
# Full yaw sweep at measured STOW (+/- .02 rad per joint). For the stock
# platform, shoulder pivot x=.227; all distal links including the cup fit
# |radial|<=.179 and |tangent|<=.031; nominal arm radius <=.319 m.
# Inflate for a level-field trial assuming <=.015 rad roll and pitch each.
# The floor edge constrains the wheels, not the elevated arm.
HULL, WHEEL_HULL = .340, .317
TRACK_LIMIT = .015
# Tracking + stock .5s timeout + static margin + 10mm each for
# localization and coast. Design assumptions, not measured worst cases.
RESERVE = TRACK_LIMIT + MAX_SPEED * .5 + MARGIN + .010 + .010
STOP_EPS = .005  # Enter the zero-translation terminal mode at the original radius.
VIEW_EPS = .010  # Measured viewing position; still strictly within TRACK_LIMIT.
ALIGN_YAW = .015  # Leave margin for measured settling before the view check.
ALIGN_DEADBAND = .010
VIEW_YAW = .025
RACK_APERTURE_X, RACK_TAIL_RESERVE = .20, .095
RACK_ARC_SPEED, RACK_MIDDLE_SPEED, RACK_MIDDLE_BUFFER = .0095, .024, .070
RACK_ARC_ENTRY, RACK_ALONG_RETREAT, RACK_REBIND_AHEAD = .003, .010, .005
RACK_APRON_HORIZON, RACK_APRON_MIN_REMAINING = .040, .001
CAL_APRON = (-.32, -.20, .045)
APRON_FRONT_OFFSET, APRON_FRONT_LOOK = .185, .10
APRON_FRONT_V, APRON_FRONT_W, APRON_FRONT_CURVATURE = .020, .040, 2.
APRON_FRONT_TRACK_RATIO = .340/.300
APRON_FRONT_CENTER_TUBE = (-.411,-.250,.030)


class RackAlongRegression(ValueError):
    def __init__(self, peak, along):
        super().__init__('rack_along_regression')
        self.peak, self.along = peak, along


def require(ok, why):
    if not ok:
        raise ValueError(why)


def clip(value, limit):
    return max(-limit, min(value, limit))


def wrap(angle):
    return atan2(sin(angle), cos(angle))


def stowed(q, dq):
    # JointTrajectoryController holds the last positions; don't infer hold
    # from the action result. Check the measured posture on every feedback.
    return (len(q) == len(dq) == 4 and
            all(abs(x-y) <= .02 for x, y in zip(q, STOW)) and
            all(abs(speed) <= .03 for speed in dq))


def scan_stop_distance(v_cap):
    return HULL + MARGIN + v_cap * .5 + .010


def scan_veto(scan, *, v_cap=MAX_SPEED):
    """Project the actual 360-bin P11 scan into the short stopping envelope."""
    require(scan.header.frame_id == 'lidar_link' and len(scan.ranges) == 360 and
            abs(scan.angle_min + pi) < 1e-6 and abs(scan.angle_increment - pi/180) < 1e-6 and
            abs(scan.range_min - .17) < 1e-6 and abs(scan.range_max - 9.) < 1e-6,
            'scan_geometry')
    minimum, count = float('inf'), 0
    for i, r in enumerate(scan.ranges):
        if r == float('inf'):
            continue
        require(isfinite(r) and scan.range_min <= r <= scan.range_max, 'bad_range')
        a = scan.angle_min + i*scan.angle_increment
        # lidar_link is 60 mm behind base_footprint. Include bin uncertainty.
        d = hypot(r*cos(a) - .06, r*sin(a)) - r*scan.angle_increment/2
        minimum = min(minimum, d)
        count += 1
    require(count >= 12, 'unobserved_scan')
    require(minimum > scan_stop_distance(v_cap), 'obstacle')
    return minimum


def swept_clearance(grid, path):
    """Continuous disk bounds over straight edges and all possible turns."""
    # P12 clearance uses RADIUS and also counts the floor boundary. Separate
    # that edge here: only wheels need support. For real solids, the same
    # rectangles include the marked entrance strips, all boxes and both rails.
    free = float('inf')
    for a, b in zip(path, path[1:]):
        length = dist(a, b)
        n = max(1, ceil(length/.002))
        for i in range(n+1):
            x, y = (s+(t-s)*i/n for s, t in zip(a, b))
            edge = min(x-grid.x0, grid.x1-x, y-grid.y0, grid.y1-y) - WHEEL_HULL
            solids = min(hypot(max(0., abs(x-cx)-w/2), max(0., abs(y-cy)-h/2))
                         for cx, cy, w, h in grid.rects) - HULL
            free = min(free, min(edge, solids) - length/(2*n))
    return free


@dataclass
class Route:
    start: tuple
    end: tuple
    final_yaw: float
    static_min: float
    grid_points: tuple
    path: tuple
    index: int = 0
    finalizing: bool = False
    rack_middle: int | None = None
    rack_peak: float | None = None

    def rack_arc_segment(self, i):
        return (self.rack_middle is not None and RACK_APERTURE_X <= self.path[i][0]
                and i not in (self.rack_middle, len(self.path)-2))

    def rack_progress_segment(self, i):
        return self.rack_middle is not None and self.path[i][0] >= RACK_APERTURE_X

    def rack_apron_remaining(self, pose):
        return ((self.end[0]-pose[0])*cos(self.final_yaw) +
                (self.end[1]-pose[1])*sin(self.final_yaw))

    def linear_cap(self, pose):
        # Only the first opt-in rack curve has a slower speed profile. The
        # straight middle may cruise only beyond 55mm lookahead plus 15mm.
        if self.rack_middle is None or max(pose[0], self.path[self.index][0]) < RACK_APERTURE_X:
            return MAX_SPEED
        if self.index == self.rack_middle:
            a, b = self.path[self.index:self.index+2]
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = hypot(dx, dy)
            progress = ((pose[0]-a[0])*dx+(pose[1]-a[1])*dy)/length
            if RACK_MIDDLE_BUFFER <= progress <= length-RACK_MIDDLE_BUFFER:
                return RACK_MIDDLE_SPEED
        if self.index > self.rack_middle:
            # Keep the existing cap and bound translation by the measured
            # runway over the stock controller's .5s command timeout.
            return min(RACK_ARC_SPEED, max(0., self.rack_apron_remaining(pose))/.5)
        return RACK_ARC_SPEED

    @classmethod
    def plan(cls, grid, start):
        start = tuple(start)
        require(dist(start, (-.4, 0.)) <= .025, 'outside_entrance')
        result = grid.plan(start, VIEW[:2])
        require(result['status'] == 'ok', 'route_' + result['status'])
        path = tuple(result['path'])
        clearance = swept_clearance(grid, path)
        require(clearance > RESERVE, 'insufficient_corridor')
        # Remove the grid's staircase where a measured-start shortcut has
        # essentially the same conservative clearance. Sample at most three
        # existing bends to keep execution inside the live-input time budget.
        last = len(path) - 1
        min_shortcut = max(RESERVE, clearance - .001)  # half the existing 2mm audit pitch
        bends = [path[j] for j in sorted({last//3, last//2, last*2//3}) if 0 < j < last]
        shortcuts = [(path[0], b, path[-1]) for b in bends]
        for candidate in sorted(shortcuts, key=lambda p: dist(p[0], p[1]) + dist(p[1], p[2])):
            if (minimum := swept_clearance(grid, candidate)) > min_shortcut:
                return cls(start, path[-1], VIEW[2], minimum, path, candidate)
        return cls(start, path[-1], VIEW[2], clearance, path, path)

    def at_view(self, pose):
        """Apply the original measured position/yaw gate after wheel stop."""
        return (self.finalizing and all(map(isfinite, pose)) and
                dist(pose[:2], self.end) <= VIEW_EPS and
                abs(wrap(self.final_yaw - pose[2])) <= VIEW_YAW)

    def command(self, pose, *, rack_resume=False):
        x, y, yaw = pose
        require(all(map(isfinite, pose)), 'invalid_pose')
        path = self.path
        # Advance only through the ordered, reaudited path; no global index jump.
        start = self.index
        rack_arc_before = self.rack_arc_segment(start)
        best = float('inf')
        for j in range(start, min(start+3, len(path)-1)):
            a, b = path[j:j+2]
            dx, dy = b[0]-a[0], b[1]-a[1]
            along_fraction = ((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy)
            t = max(0., min(1., along_fraction))
            on_arc = self.rack_arc_segment(j)
            if j > start and (rack_arc_before or on_arc):
                if j != start+1 or (on_arc and t*hypot(dx,dy) < RACK_ARC_ENTRY):
                    break
            point = (a[0]+t*dx, a[1]+t*dy)
            gap = dist((x, y), point)
            if gap > best:
                break
            best, selected, aim, signed_fraction = gap, j, point, along_fraction
        require(best <= TRACK_LIMIT, 'route_deviation')
        if rack_resume or self.rack_progress_segment(selected):
            along = sum(dist(a,b) for a,b in zip(path[:selected], path[1:selected+1]))
            along += dist(path[selected], aim)
            # A negative projection is a veto only. Clipping it to the
            # segment start could otherwise hide a retreat after commitment.
            observed_along = along+min(0., signed_fraction)*dist(path[selected], path[selected+1])
            peak = self.rack_peak
            if rack_resume:
                require(peak is not None and (rack_arc_before or self.rack_arc_segment(selected))
                        and peak <= observed_along <= peak+RACK_REBIND_AHEAD,
                        'rack_along_regression_unresolved')
            elif peak is not None and (rack_arc_before or self.rack_arc_segment(selected)):
                require(along-peak <= TRACK_LIMIT, 'rack_along_jump')
                if peak-observed_along >= RACK_ALONG_RETREAT:
                    raise RackAlongRegression(peak, observed_along)
            self.rack_peak = along if peak is None else max(peak, along)
        self.index = selected
        left = .055
        for b in path[self.index+1:]:
            segment = dist(aim, b)
            if segment >= left:
                aim = tuple(s+(e-s)*left/segment for s, e in zip(aim, b))
                break
            left -= segment
            aim = b
        d = dist((x, y), self.end)
        if (self.rack_middle is not None and not self.finalizing and d > STOP_EPS
                and left > 0. and aim == self.end):
            remaining = self.rack_apron_remaining(pose)
            require(remaining > RACK_APRON_MIN_REMAINING, 'rack_terminal_runway_exhausted')
            # Only the bearing uses the virtual point. Progress, measured
            # waypoint/latch and independently swept path stay at self.end.
            extension = min(left, max(0., RACK_APRON_HORIZON-remaining))
            aim = (self.end[0]+extension*cos(self.final_yaw),
                   self.end[1]+extension*sin(self.final_yaw))
        if d <= STOP_EPS:
            self.finalizing = True
        if self.finalizing:
            # Never chase the discontinuous bearing of a millimetre-scale
            # position error after arriving. Align in place or abort.
            require(d <= TRACK_LIMIT, 'terminal_position_drift')
            error = wrap(self.final_yaw-yaw)
            reached = d <= VIEW_EPS and abs(error) <= ALIGN_YAW
            w = clip(2.5*error, MAX_TURN) if abs(error) > ALIGN_DEADBAND else 0.
            return (0., 0., True) if reached else (0., w, False)
        error = wrap(atan2(aim[1]-y, aim[0]-x)-yaw)
        v = min(MAX_SPEED, 1.7*d) if abs(error) < .06 else 0.
        w = clip(2.5*error, MAX_TURN) if abs(error) > .02 else 0.
        return v, w, False

def apron_front_clearance(grid):
    """Stock all-yaw hull and wheel-floor bounds over the fixed staging tube."""
    lo, hi, half = APRON_FRONT_CENTER_TUBE
    floors = min(lo-grid.x0,grid.x1-hi,-half-grid.y0,grid.y1-half)-WHEEL_HULL
    solids = min(hypot(max(0.,lo-cx-w/2,cx-w/2-hi),
                       max(0.,-half-cy-h/2,cy-h/2-half))
                 for cx,cy,w,h in grid.rects)-HULL
    return min(floors,solids)


class ApronFrontRoute(Route):
    """Guide the straight approach via the virtual front, guard the real center."""
    def front_runway(self, pose):
        require(self.end[1] == 0. and self.final_yaw == 0., 'apron_front_not_authored_straight')
        remaining = self.end[0]-pose[0]
        require(remaining > .001, 'apron_front_runway_exhausted')
        return remaining

    def command(self, pose, *, rack_resume=False):
        require(not rack_resume, 'apron_front_no_rebase')
        # Keep the exact true-center path/15mm deviation and 5mm latch/yaw
        # checks; the original center bearing must never steer this stage.
        _, _, done = super().command(pose)
        if self.finalizing:
            require(done, 'apron_front_terminal_yaw_unqualified')
            return 0., 0., True
        x, y, yaw = pose
        heading = wrap(yaw)
        require(x >= -.403 and abs(heading) <= .050, 'apron_front_pose_bound')
        remaining = self.front_runway(pose)
        v = min(APRON_FRONT_V, 1.7*dist(pose[:2],self.end), remaining/.5)
        front_cross = y+APRON_FRONT_OFFSET*sin(heading)
        curvature = clip(-2.*heading/APRON_FRONT_LOOK-front_cross/APRON_FRONT_LOOK**2,
                         APRON_FRONT_CURVATURE)
        return v, clip(v*curvature*APRON_FRONT_TRACK_RATIO,APRON_FRONT_W), False

    def cap_front_twist(self, pose, speed, turn):
        # Apply these again after the stock slew, including the actual
        # written speed. This mode never issues a zero-linear rotation.
        require(isfinite(speed) and isfinite(turn) and speed >= 0., 'apron_front_bad_twist')
        speed = min(speed,APRON_FRONT_V,self.front_runway(pose)/.5)
        angular_limit = min(APRON_FRONT_W,speed*APRON_FRONT_CURVATURE*APRON_FRONT_TRACK_RATIO)
        return speed, clip(turn,angular_limit)


def rack_viewpoints(cfg):
    """Two unlabeled inner rack viewpoints, chosen only from the stock map."""
    rows, columns = cfg['storage_rows'], cfg['storage_columns']
    require(all(map(isfinite, (*rows, *columns))) and len(rows) >= 1 and len(set(columns)) >= 2,
            'bad_rack_map_geometry')
    inner = sorted(sorted(set(columns), key=lambda y: (abs(y), y))[:2])
    require(inner[0] < 0 < inner[1] and abs(inner[0]+inner[1]) < 1e-9,
            'rack_inner_bays_not_symmetric')
    x = min(rows)-.72
    return tuple((x, y, 0.) for y in inner)


def calibration_center(origin, v, w, seconds):
    """Design hypothesis only: front-axle pivot and outer .340m track."""
    x, y, yaw = origin
    turn = w*.300/.340
    delta = turn*seconds
    if turn:
        ux = v/turn*sin(delta)+.185*(1-cos(delta))
        uy = v/turn*(1-cos(delta))-.185*sin(delta)
    else:
        ux, uy = v*seconds, 0.
    return (x+ux*cos(yaw)-uy*sin(yaw), y+ux*sin(yaw)+uy*cos(yaw), wrap(yaw+delta))


def rack_arc(path, start_yaw, end_yaw, radius):
    """Append a tangent arc sampled at no more than 13mm of arc length."""
    x, y = path[-1]
    delta = end_yaw-start_yaw
    signed_radius = radius if delta > 0 else -radius
    samples = ceil(radius*abs(delta)/.013)
    for i in range(1, samples+1):
        yaw = start_yaw+delta*i/samples
        path.append((x+signed_radius*(sin(yaw)-sin(start_yaw)),
                     y+signed_radius*(cos(start_yaw)-cos(yaw))))


def rack_route(grid, start, view, *, alternate=False):
    """Reuse the measured-start stock aperture, then a swept rack corridor."""
    start, end = tuple(start), view[:2]
    middle = None
    result = grid.plan(start, end)
    require(result['status'] == 'ok', 'rack_grid_' + result['status'])
    if alternate:
        require(.95 < end[1]-start[1] < 1.05 and abs(start[0]-end[0]) <= .015,
                'rack_alternate_start_out_of_scope')
        path = []
        for i in range(37):
            t = i/36.
            h = 3*t*t-2*t*t*t
            path.append((start[0]+(end[0]-start[0])*h+.145*sin(2*pi*t),
                         start[1]+(end[1]-start[1])*h))
        path[0], path[-1] = start, end
        require(sum(dist(a,b) for a,b in zip(path, path[1:])) < 1.35
                and swept_clearance(grid, path) > RACK_TAIL_RESERVE, 'rack_alternate_sweep')
    else:
        require(end[1] < 0, 'rack_search_order_changed')
        old = Route.plan(grid, start).path
        prefix = [old[0]]
        for a, b in zip(old, old[1:]):
            if a[0] < RACK_APERTURE_X <= b[0]:
                frac = (RACK_APERTURE_X-a[0])/(b[0]-a[0])
                join = (RACK_APERTURE_X, a[1]+(b[1]-a[1])*frac)
                entrance_yaw = atan2(b[1]-a[1], b[0]-a[0])
                break
            prefix.append(b)
        else:
            raise ValueError('rack_no_stock_aperture')
        # Two gentle opposite bends rather than the tight cubic→east turn
        # that demanded a long real pivot. Both bend radii are design-only;
        # the live route, actual feedback and swept/stop guards are unchanged.
        middle_yaw, exit_radius = -1.45, .120
        curve = [join]
        rack_arc(curve, entrance_yaw, middle_yaw, .150)
        mx, my = curve[-1]
        length = (end[1]-my-exit_radius*(cos(middle_yaw)-1.))/sin(middle_yaw)
        require(length > 2*RACK_MIDDLE_BUFFER, 'rack_middle_straight')
        middle = len(prefix)+len(curve)-1
        curve.append((mx+length*cos(middle_yaw),my+length*sin(middle_yaw)))
        rack_arc(curve, middle_yaw, view[2], exit_radius)
        require(.010 <= end[0]-curve[-1][0] <= .055 and abs(end[1]-curve[-1][1]) < 1e-9,
                'rack_east_connector')
        curve[-1] = (curve[-1][0],end[1])
        curve.append(end)
        require(swept_clearance(grid, curve) > RACK_TAIL_RESERVE, 'rack_tail_sweep')
        path = [*prefix,*curve]
        require(sum(dist(a,b) for a,b in zip(path,path[1:])) < 1.45, 'rack_entry_path_bound')
    require(all(dist(a,b) > 0 for a,b in zip(path,path[1:])), 'rack_repeated_path_point')
    clearance = swept_clearance(grid,path)
    require(clearance > RESERVE, 'rack_uncertain_swept_tube')
    # The grid proves reachability; the separately swept curve is executed.
    return Route(start, end, view[2], clearance, tuple(result['path']), tuple(path), rack_middle=middle)
