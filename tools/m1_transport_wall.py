"""Whole-room wall localization during a measured, planned M1 transport.

The plan bounds the supported area. It never supplies a pose, wall range,
fallback heading or permission to move. CarryTracker still owns active-leg
tracking and the supervisor must enforce actual payload and collision guards.
"""
from base64 import b64encode
from dataclasses import replace
from math import cos, hypot, sin

import numpy as np

from m1_carry import CarryPlan, LIFT_X, LOAD_RADIUS, PIVOT
from m1_navigation import RESERVE, TRACK_LIMIT
from m1_rack_rays import PIXEL
from m1_wall_fit_advisory import (WallFitRejected, _PRIOR_XY, _PRIOR_YAW,
                                  qualify_native_wall_row)


def _pivot(pose):
    x, y, heading = pose
    return x+PIVOT*cos(heading), y+PIVOT*sin(heading)


def _in_corridor(plan, pose, tolerance):
    # Use the finite front-axle arc, never its chord or the full circle.
    x, y = _pivot(pose)
    for segment in plan.segments:
        if segment.kind == 'arc':
            if segment.arc_projection((x, y))[2] <= tolerance:
                return True
            continue
        ax, ay = _pivot(segment.start)
        bx, by = _pivot(segment.end)
        dx, dy = bx-ax, by-ay
        length2 = dx*dx+dy*dy
        t = ((x-ax)*dx+(y-ay)*dy)/length2 if length2 > 1e-15 else 0.
        t = max(0., min(1., t))
        if hypot(x-ax-t*dx, y-ay-t*dy) <= tolerance:
            return True
    return False


def transport_wall(frame, wheel, amcl, plan, *, asof_sim_ns, asof_ingress_ns):
    """Fit a single measured scan. Preserve both same-stamp priors and TTLs."""
    if not isinstance(plan, CarryPlan) or not plan.segments or not plan.minimum_gap_m > RESERVE:
        raise WallFitRejected('missing_qualified_transport_plan')
    # No first-rack lower-ray supplements away from the entrance. The high
    # projection already removes the arm; exclude possible lifted-box returns
    # too, without filling occluded columns or modifying the original packet.
    row = frame.row
    if not plan.returning:
        ranges = frame.high.copy()
        r = ranges[1:-1]
        near = np.flatnonzero(np.isfinite(r))
        x = r[near]*PIXEL[0][near]-.06
        y = r[near]*PIXEL[1][near]
        r[near[np.hypot(x-LIFT_X, y) <= LOAD_RADIUS+TRACK_LIMIT]] = np.inf
        row = replace(row, ranges_f32le_b64=b64encode(ranges.astype('<f4')).decode('ascii'))
    fix = qualify_native_wall_row(row, wheel, amcl, asof_sim_ns=asof_sim_ns,
                                  asof_ingress_ns=asof_ingress_ns,
                                  pixel_angles=True, transport=True)
    prior_bound = TRACK_LIMIT + _PRIOR_XY + 2*PIVOT*sin(_PRIOR_YAW/2)
    if not all(_in_corridor(plan, prior.map_xyyaw, prior_bound) for prior in (wheel, amcl)):
        raise WallFitRejected('transport_prior_off_route')
    if not _in_corridor(plan, fix.map_xyyaw, TRACK_LIMIT):
        raise WallFitRejected('transport_wall_off_route')
    return fix
