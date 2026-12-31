"""Conservative low-ray supplement for the stock first-rack wall advisory.

Only the far wall is eligible. Neither a nearest-point navigation scan nor a
predicted map intersection is a measurement of the wall. Keep all existing
high returns and pass the result to the unchanged two-prior wall qualifier.
"""
import math

import numpy as np

from m1_rack_rays import AZIMUTH, ELEVATION, NATIVE, PIXEL, SLOPE
from m1_wall_fit_advisory import (
    WallFitRejected, _PRIOR_XY, _PRIOR_YAW, _associate, _gap,
)


# Signed physical faces from _associate: y=+2, y=-2 and x=6, respectively.
_SIDE_FACES = (2, 7)
_FAR_FACE = 8
_PLANE_TOL = .008
_RING = 5  # -0.35 + 5 * 0.95/15 rad. Steeper beams can hit cargo in this column.


def _wall_normal(points, priors):
    """A side wall tangent is a far wall normal in the stock rectangular room."""
    if len(points) < 8:
        return None
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    normal = axes[0]
    for _, _, yaw in priors:
        expected = np.array((math.cos(yaw), -math.sin(yaw)))
        if normal @ expected < 0:
            normal = -normal
        if normal @ expected < math.cos(_PRIOR_YAW):
            return None
    distances = points @ axes[1]
    inliers = abs(distances - np.median(distances)) < _PLANE_TOL
    if (inliers.sum() < 8 or 2 * inliers.sum() <= len(points)
            or np.ptp(points[inliers] @ normal) < .20):
        return None
    return normal


def _candidate_rays(x, y, z, priors, pixel_angles):
    """Only use the measured downward beam where its path clears stock cargo."""
    x, y, z = (axis[_RING, 1:-1] for axis in (x, y, z))
    radius = np.hypot(x, y)
    height = .40 + z
    # From the first rack all far-wall rays exceed 5 m, outside the robot
    # masks. Ignore both native seam columns, as in the final qualifier.
    valid = ((radius > 5.) & (radius <= 9.) & (height >= .05) & (height < .26))
    if (np.any(abs(np.arctan2(y[valid], x[valid]) - AZIMUTH[valid]) > 1e-4)
            or np.any(abs(np.arctan2(z[valid], radius[valid])
                          - ELEVATION[_RING]) > 1e-4)):
        raise WallFitRejected('unexpected_native_low_ray')
    # The last low object ends at x < 3.65 (bar at 3.60 m). The descending
    # beam must still be above 26 cm there under BOTH priors. A nearer return
    # on another ring neither proves nor disproves this beam's visibility.
    cols = np.flatnonzero(valid)
    for px, _, yaw in priors:
        to_bar = 3.65 - (px - .06 * math.cos(yaw))
        dx = radius[cols] * np.cos(AZIMUTH[cols] + yaw)
        clears = (dx > to_bar) & (-z[cols] * to_bar < (.40 - .26) * dx)
        if pixel_angles:
            # Also check the effective beam's height when crossing the bars.
            dx_unit = PIXEL[0][cols]*math.cos(yaw) - PIXEL[1][cols]*math.sin(yaw)
            clears &= (dx_unit > 0) & (-SLOPE[_RING, cols]*to_bar < (.40 - .26)*dx_unit)
        cols = cols[clears]
    result = np.full_like(radius, np.inf)
    result[cols] = radius[cols]
    return result


def supplement_native_ranges(x, y, z, high, odom_xyyaw, amcl_xyyaw, *, pixel_angles=False):
    """Fill previously empty columns using one organized lidar_link frame.

    The caller binds the original high-wall projection, ring order and both
    map-frame priors to this cloud. A low ray may join an existing high plane,
    never establish one. No time interpolation, pose estimate or motion grant.
    """
    axes = tuple(np.asarray(axis, dtype=float) for axis in (x, y, z))
    result = np.array(high, dtype='<f4', copy=True)
    if result.shape != (360,) or any(axis.shape != (16, 360) for axis in axes):
        raise WallFitRejected('unexpected_native_wall_layout')
    priors = np.asarray((odom_xyyaw, amcl_xyyaw), dtype=float)
    if (priors.shape != (2, 3) or not np.isfinite(priors).all()
            or _gap(*priors, _PRIOR_XY, _PRIOR_YAW)):
        raise WallFitRejected('wall_priors_disagree')

    rays = PIXEL if pixel_angles else NATIVE
    low = _candidate_rays(*axes, priors, pixel_angles)
    original = result[1:-1]
    missing = np.isposinf(original)
    if not np.any(missing & np.isfinite(low)):
        return result
    ranges = np.where(missing, low, original)
    a, faces, _, _ = _associate(priors[0], ranges, rays)
    b, other, _, _ = _associate(priors[1], ranges, rays)
    shared = a & b & (faces == other)
    # In this part of the room only ring 6 (+.03 rad) can hit the upper
    # far wall. Require a matching original return at least 60 mm above
    # the entire low band, not just a 2D range near the expected plane.
    x6, y6, z6 = (axis[6, 1:-1] for axis in axes)
    upper = ((np.hypot(x6, y6).astype('<f4') == original)
             & (.40 + z6 >= .32) & (.40 + z6 <= .61))
    anchors = shared & ~missing & upper & (faces == _FAR_FACE)
    candidates = shared & missing & (faces == _FAR_FACE)
    if not candidates.any() or anchors.sum() < 3:
        return result

    # Resolve the far plane from high returns alone. Fit each side separately
    # to reject inconsistent headings. Neither fit sees the proposed low rays.
    points = np.column_stack(rays) * np.where(shared, ranges, 0.)[:, None]
    normals = [_wall_normal(points[shared & ~missing & (faces == face)], priors)
               for face in _SIDE_FACES]
    if any(n is None for n in normals) or np.linalg.norm(normals[0] - normals[1]) > .003:
        return result
    projections = np.asarray(normals) @ points.T
    planes = np.median(projections[:, anchors], axis=1)
    for px, _, yaw in priors:
        if np.any(abs(px - .06 * math.cos(yaw) + planes - 6.) > _PRIOR_XY):
            return result
    coplanar = np.all(abs(projections - planes[:, None]) < _PLANE_TOL, axis=0)
    support = anchors & coplanar
    if (support.sum() < 3 or 2 * support.sum() <= anchors.sum()
            or not np.any(support[1:] & support[:-1])):
        return result
    # Native adjacent azimuths must corroborate one another, even if a self
    # occlusion separates this low cluster from the observed upper wall.
    accepted = candidates & coplanar
    adjacent = accepted[1:] & accepted[:-1]
    add = np.r_[False, adjacent] | np.r_[adjacent, False]
    original[add] = low[add]
    return result
