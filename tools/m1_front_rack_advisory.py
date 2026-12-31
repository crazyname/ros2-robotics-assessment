"""Guidance for the isolated, first stock rack view. No ROS or motion authority.

The .340 m effective track and .185 m forward pivot affect guidance only;
the physical base center still owns the swept field, observed deviation and
measured stop. No detected target or simulator pose is an input.
"""
from dataclasses import dataclass
from math import atan2, ceil, cos, dist, hypot, isfinite, sin

from m1_navigation import (APRON_FRONT_LOOK, APRON_FRONT_V, APRON_FRONT_W, MAX_SPEED, MAX_TURN,
                           RESERVE, TRACK_LIMIT, Route, clip, rack_viewpoints, require,
                           swept_clearance, wrap)

STOCK_TRACK_M = .300
EFFECTIVE_TRACK_M = .340
FRONT_PIVOT_M = .185
ARC_RADIUS_M = .180
ARC_HEADING_RAD = 1.10
FRONT_TURN_X_M = .240
ARC_V_M_S, MIDDLE_V_M_S, MIDDLE_BUFFER_M = .0095, .024, .070
ANGLE_GAIN_S, CROSS_GAIN_M_S = 2.5, 8.0
REAR_SAGITTA_DEBIT_M = .0005
TAIL_RESERVE_M, MAX_CENTER_LENGTH_M = .095, 1.45
FRONT_ARC_STAGE_X_M, FRONT_CURVATURE_LIMIT_M = .225, 8.


def _arc(start, finish_yaw, radius):
    x, y, yaw = start
    dt = finish_yaw-yaw
    radius_signed = radius if dt > 0 else -radius
    # Bound travel of the back-projected center, not only the front sample.
    steps = ceil((radius+FRONT_PIVOT_M)*abs(dt)/.015)
    for i in range(1, steps+1):
        h = yaw+dt*i/steps
        yield (x+radius_signed*(sin(h)-sin(yaw)),
               y+radius_signed*(cos(yaw)-cos(h)), h)


def _project(point, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = hypot(dx, dy)
    require(length > 0., 'front_reference_repeated_point')
    px, py = point[0]-a[0], point[1]-a[1]
    along = (px*dx+py*dy)/length
    fraction = min(1., max(0., along/length))
    error = (-px*dy+py*dx)/length
    closest = (a[0]+fraction*dx, a[1]+fraction*dy)
    return dist(point, closest), along, fraction, error, length


class FrontRackCenterRoute(Route):
    # The new calibrated center begins its turn at x=.055. Reuse the old
    # ordered cursor/retreat test here, not the old rack's x=.20 hinge.
    def rack_progress_segment(self, i):
        return i >= 2

    def rack_arc_segment(self, i):
        return self.rack_progress_segment(i) and i not in (self.rack_middle,len(self.path)-2)


@dataclass(frozen=True)
class FrontRackPlan:
    view: tuple
    front: tuple
    center: tuple
    grid_path: tuple
    middle: int
    whole_clearance_m: float
    turn_clearance_m: float
    length_m: float

    def center_route(self):
        # The stock true-center route still owns deviation/latch logic.
        return FrontRackCenterRoute(self.center[0], self.center[-1], self.view[2],
                                    self.whole_clearance_m, self.grid_path, self.center,
                                    rack_middle=self.middle)


def propose_first_rack(grid, cfg, start, *, left=False):
    require(len(start) == 3 and all(map(isfinite, start)) and
            abs(start[0]+.400) <= .003 and abs(start[1]) <= .002 and
            abs(wrap(start[2])) <= .006, 'front_reference_outside_authored_start')
    view = rack_viewpoints(cfg)[int(left)]
    side = 1 if left else -1
    require(side*view[1] > 0. and view[2] == 0., 'front_reference_not_first_stock_bay')
    end_x, end_y, end_yaw = view
    front = [(start[0]+FRONT_PIVOT_M, start[1], 0.), (.095, 0., 0.),
             (FRONT_TURN_X_M, 0., 0.)]
    front.extend(_arc(front[-1], side*ARC_HEADING_RAD, ARC_RADIUS_M))
    middle = len(front)-1
    x, y, h = front[-1]
    length = (end_y-y+side*ARC_RADIUS_M*(cos(h)-1.))/sin(h)
    require(length > 2*MIDDLE_BUFFER_M, 'front_reference_middle_too_short')
    front.append((x+length*cos(h), y+length*sin(h), h))
    front.extend(_arc(front[-1], end_yaw, ARC_RADIUS_M))
    end_fx = end_x+FRONT_PIVOT_M
    require(.020 <= end_fx-front[-1][0] <= .090
            and abs(front[-1][1]-end_y) <= 1e-9, 'front_reference_missing_east_connector')
    front.append((end_fx, end_y, end_yaw))
    center = tuple((x-FRONT_PIVOT_M*cos(h), y-FRONT_PIVOT_M*sin(h)) for x,y,h in front)
    length = sum(dist(a,b) for a,b in zip(center,center[1:]))
    swept = swept_clearance(grid,center)
    tail = swept_clearance(grid,center[2:])-REAR_SAGITTA_DEBIT_M
    reach = grid.plan(center[0],center[-1])
    require(reach['status'] == 'ok' and swept > RESERVE and tail > TAIL_RESERVE_M
            and length < MAX_CENTER_LENGTH_M, 'front_reference_unqualified_sweep')
    return FrontRackPlan(view,tuple(front),center,tuple(reach['path']),middle,swept,tail,length)


@dataclass(frozen=True)
class Advice:
    v_ceiling_m_s: float
    w_request_rad_s: float
    arrived: bool
    front_segment: int
    true_center_segment: int
    authorizes_motion: bool = False


class FrontRackAdvisory:
    def __init__(self, plan):
        self.plan = plan
        self.center = plan.center_route()
        self.front_index = 0

    def advice(self, base_pose, last_speed_m_s):
        require(len(base_pose) == 3 and all(map(isfinite,base_pose)) and
                isfinite(last_speed_m_s) and 0. <= last_speed_m_s <= MAX_SPEED,
                'front_reference_bad_inputs')
        _, _, done = self.center.command(base_pose)
        # Do not rotate in place at the endpoint: that would slide the base
        # center away from the already checked stop. Fail if it is not aligned.
        if self.center.finalizing:
            require(done, 'front_rack_terminal_yaw_unqualified')
            return Advice(0.,0.,True,self.front_index,self.center.index)
        xx, yy, heading = base_pose
        point = (xx+FRONT_PIVOT_M*cos(heading), yy+FRONT_PIVOT_M*sin(heading))
        plan = self.plan
        best = None
        for j in range(self.front_index,min(self.front_index+3,len(plan.front)-1)):
            a,b = plan.front[j:j+2]
            match = _project(point,a[:2],b[:2])
            if best is not None and match[0] > best[0][0]:
                break
            best = match,j
        require(best is not None and best[0][0] <= TRACK_LIMIT,'front_reference_deviation')
        (gap,along,fraction,cross,length),i = best
        self.front_index = i
        a,b = plan.front[i:i+2]
        ref_yaw = wrap(a[2]+fraction*wrap(b[2]-a[2]))
        yaw_error = wrap(ref_yaw-heading)
        require(abs(yaw_error) <= .150, 'front_heading_not_admitted')
        kappa = 0.
        d = dist(base_pose[:2],plan.view[:2])
        if i < 2:
            cap = min(APRON_FRONT_V if xx < -.28 else MAX_SPEED,1.7*d)
            if point[0] >= FRONT_ARC_STAGE_X_M:
                cap = min(cap,ARC_V_M_S)
            curvature = clip(2.*yaw_error/APRON_FRONT_LOOK-cross/APRON_FRONT_LOOK**2,2.)
            request = clip(cap*curvature*EFFECTIVE_TRACK_M/STOCK_TRACK_M,APRON_FRONT_W)
            return Advice(cap,request,False,i,self.center.index)
        if i == plan.middle:
            cap = MIDDLE_V_M_S if MIDDLE_BUFFER_M <= along <= length-MIDDLE_BUFFER_M else ARC_V_M_S
        else:
            cap = ARC_V_M_S
            if i < len(plan.front)-2:
                kappa = (1. if b[2] > a[2] else -1.)/ARC_RADIUS_M
            else:
                runway = (plan.view[0]-xx)*cos(plan.view[2])+(plan.view[1]-yy)*sin(plan.view[2])
                require(runway > .001, 'front_reference_signed_runway')
                cap = min(cap,runway/.5)
        cap = min(cap,1.7*d)
        reference_v = min(cap,max(last_speed_m_s,ARC_V_M_S))
        effective_w = reference_v*kappa + ANGLE_GAIN_S*yaw_error - CROSS_GAIN_M_S*cross
        request = clip(effective_w*EFFECTIVE_TRACK_M/STOCK_TRACK_M,MAX_TURN)
        return Advice(cap,request,False,i,self.center.index)

    @staticmethod
    def cap_twist(advice, speed, turn):
        require(isfinite(speed) and speed >= 0. and isfinite(turn),
                'front_reference_bad_twist')
        speed = min(speed,advice.v_ceiling_m_s)
        straight = advice.front_segment < 2
        curvature = 2. if straight else FRONT_CURVATURE_LIMIT_M
        limit = min(APRON_FRONT_W if straight else MAX_TURN,
                    speed*curvature*EFFECTIVE_TRACK_M/STOCK_TRACK_M)
        return speed, clip(turn,limit)
