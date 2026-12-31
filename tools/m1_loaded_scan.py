"""Extra veto for a P11 navigation scan while carrying in the fixed LIFT pose.

The caller still checks scan_veto, the pose/scan stamp and source, live
attachment, arm hold and CarryTracker. This check grants no velocity lease.
"""
from math import isfinite, pi

import numpy as np

from m1_carry import CarryPlan, LIFT_X, LOAD_RADIUS, _clearance, reserve_for_speed
from m1_navigation import HULL, MAX_SPEED, RESERVE, require
from p12_plan import MARGIN


# P11 navigation bins, not the 359 intervals of the native wall scan.
_STEP = pi/180
_ANGLE = np.arange(360)*_STEP-pi
_COS, _SIN = np.cos(_ANGLE), np.sin(_ANGLE)
# CarryTracker bounds v + turn_radius*abs(w) for all points of the load.
_STOP = MARGIN + MAX_SPEED*.5 + .010
_RAIL_HALF_X = .075/2 + .0004  # Include the outer stripe in field.add_bar.


def check_loaded_scan(pose, ranges, plan, *, segment=None):
    """Return nearest conservative base-center range or veto with ValueError.

    pose is map-frame base_footprint (x,y,yaw). ranges must be the original
    360-bin P11 LaserScan.ranges at that stamp. Positive infinity means no
    observation. Neither a missing ray nor a successful call proves free space.
    Live callers supply the active segment. Without an index, reserve for the
    fastest certified P2/P3 leg even when a scan arrives during a handoff.
    """
    require(isinstance(plan, CarryPlan) and plan.segments and not plan.returning
            and type(plan.minimum_gap_m) in (int, float) and type(plan.rail_gap_m) in (int, float)
            and isfinite(plan.minimum_gap_m) and plan.minimum_gap_m > RESERVE
            and plan.rail_x == 3.60 and .85 <= plan.rail_gap_m <= 1.05,
            'loaded_scan_requires_carry_plan')
    if segment is None:
        cap = (max(plan.certified_speed(i) for i in range(len(plan.segments)))
               if plan.speed_profile in ('p2', 'p3') else MAX_SPEED)
    else:
        require(type(segment) is int and 0 <= segment < len(plan.segments), 'loaded_scan_bad_segment')
        cap = plan.certified_speed(segment)
    stop = _STOP + (cap-MAX_SPEED)*.5
    reserve = reserve_for_speed(cap)
    base = np.asarray(pose)
    require(base.shape == (3,) and base.dtype.kind in 'fiu' and np.isfinite(base).all()
            and 0. < base[0] < 6. and abs(base[1]) < 2. and abs(base[2]) <= pi,
            'loaded_scan_invalid_pose')
    data = np.asarray(ranges)
    require(data.shape == (360,) and data.dtype.kind in 'fiu'
            and np.all(np.isposinf(data) | ((data >= .17) & (data <= 9.))),
            'loaded_scan_invalid_ranges')
    seen = np.isfinite(data)
    # Turns can sweep either side of the load. Require at least the stock
    # twelve returns distributed around the robot, not a lone wall patch.
    require(np.all(seen.reshape(4, 90).sum(axis=1) >= 3), 'loaded_scan_unobserved')

    # The P11 projection already masks the body and high arm returns. A
    # remaining near hit has no height or identity: never discard the front
    # sector or assume a return inside the attachment bound is our box.
    r = data[seen].astype(float, copy=False)
    x, y = r*_COS[seen]-.06, r*_SIN[seen]
    uncertainty = r*(_STEP/2)
    distance = np.hypot(x, y)-uncertainty
    require(distance.min() > HULL+stop, 'loaded_scan_body_obstacle')
    # The .322 m tip-centered disk also encloses the whole LIFT arm
    # rectangle [.17,.53] x [-.055,.055] in base coordinates.
    require(np.all(np.hypot(x-LIFT_X, y)-uncertainty > LOAD_RADIUS+stop),
            'loaded_scan_payload_obstacle')

    # The .40 m scanner can see over a .20 m rail. Independently check both
    # physical bars against the current chassis, arm and suspended load.
    rails = [(plan.rail_x, side*(plan.rail_gap_m/2+.40), _RAIL_HALF_X, .40)
             for side in (-1., 1.)]
    require(_clearance(base.astype(float)[None, :], rails, False)[0] > reserve,
            'loaded_scan_low_rail')
    if abs(base[0]-plan.rail_x) <= _RAIL_HALF_X:
        require(abs(base[1])+HULL+reserve < plan.rail_gap_m/2, 'loaded_scan_outside_gate')
    return float(distance.min())
