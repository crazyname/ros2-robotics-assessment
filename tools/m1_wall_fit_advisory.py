"""Native high-wall fit for stock first-rack and transport observations.

The caller must verify the archive manifest, original source identities and
unique scan/pose receipts before constructing these inputs. This module does
not publish anything or provide a certified error bound or motion authority.
It only supports the authored 6 x 4 m room and its stock lidar mount.
"""

from base64 import b64decode
from dataclasses import dataclass
import math

import numpy as np

from m1_rack_rays import AZIMUTH, NATIVE, PIXEL, STEP


# Actual authored collision boxes, in map coordinates, with no bars or cargo.
# Rows are left wall, right wall, far wall and the two short entrance walls.
_BOXES = np.array(((-.06, 6.06, 2., 2.06), (-.06, 6.06, -2.06, -2.),
                   (6., 6.06, -2., 2.), (-.06, 0., -2., -.5),
                   (-.06, 0., .5, 2.)))
_PRIOR_XY = .035
_PRIOR_YAW = .035
_MAX_AGE_NS = 120_000_000


class WallFitRejected(ValueError):
    """A captured frame does not support an independent local proposal."""


@dataclass(frozen=True)
class OriginalPose:
    stamp_ns: int
    ingress_ns: int
    map_xyyaw: tuple[float, float, float]


@dataclass(frozen=True)
class NativeWallRow:
    stamp_ns: int
    ingress_ns: int
    frame_id: str
    step_rad: float
    ranges_f32le_b64: str


@dataclass(frozen=True)
class WallProposal:
    stamp_ns: int
    scan_ingress_ns: int
    map_xyyaw: tuple[float, float, float]
    inliers_xy: tuple[int, int]
    physical_boxes: tuple[int, ...]
    median_residual_m: float
    worst_residual_m: float
    min_singular: float


def _pose(value, *, left=False, docking=False, transport=False, multi_bay=False):
    p = np.asarray(value.map_xyyaw, dtype=float)
    if transport:
        if (left or docking or p.shape != (3,) or not np.isfinite(p).all()
                or abs(p[2]) > math.pi or not 0. < p[0] < 6. or abs(p[1]) >= 2.):
            raise WallFitRejected('prior_outside_stock_transport_room')
        return p
    if multi_bay:
        if (p.shape != (3,) or not np.isfinite(p).all() or abs(p[2]) > math.pi
                or not -.45 <= p[0] <= (.90 if docking else .90) or abs(p[1]) >= 1.85):
            raise WallFitRejected('prior_outside_stock_first_rack_scope')
        if docking and not (.54 <= p[0] <= .90
                            and any(abs(p[1]-by) < .05 for by in (-1.5, -.5, .5, 1.5))
                            and abs(p[2]) < .06):
            raise WallFitRejected('outside_straight_dock')
        return p
    if (p.shape != (3,) or not np.isfinite(p).all() or abs(p[2]) > math.pi
            or not -.45 <= p[0] <= (.90 if docking else .65) or not -.58 <= (-p[1] if left else p[1]) <= .14):
        raise WallFitRejected('prior_outside_stock_first_rack_scope')
    if docking and not (.54 <= p[0] <= .90 and abs(abs(p[1])-.5) < .05 and abs(p[2]) < .06):
        raise WallFitRejected('outside_straight_dock')
    return p


def _gap(a, b, xy, yaw):
    return (np.linalg.norm(a[:2] - b[:2]) > xy
            or abs(math.remainder(a[2] - b[2], 2 * math.pi)) > yaw)


def _associate(pose, ranges, rays):
    du, dv = rays
    x, y, heading = pose
    c, s = math.cos(heading), math.sin(heading)
    u, v = c*du - s*dv, s*du + c*dv
    x, y = x - .06*c, y - .06*s  # stock lidar_link extrinsic, no pose shift
    with np.errstate(divide='ignore', invalid='ignore'):
        tx = (_BOXES[:, :2, None] - x) / u
        ty = (_BOXES[:, 2:, None] - y) / v
        x0, x1 = np.min(tx, axis=1), np.max(tx, axis=1)
        y0, y1 = np.min(ty, axis=1), np.max(ty, axis=1)
        near, far = np.maximum(x0, y0), np.minimum(x1, y1)
        hits = np.where((near >= .17) & (near <= far), near, np.inf)
        box = hits.argmin(axis=0)
        k = np.arange(AZIMUTH.size)
        t = hits[box, k]
        vertical = x0[box, k] >= y0[box, k]
        # Signed face: xmin/xmax/ymin/ymax in that physical box.
        side = np.where(vertical, u < 0, 2 + (v < 0))
        face = 4*box + side
        level = _BOXES[box, side]
        tangent = np.where(vertical, y + t*v, x + t*u)
        lower = np.where(vertical, _BOXES[box, 2], _BOXES[box, 0])
        upper = np.where(vertical, _BOXES[box, 3], _BOXES[box, 1])
        tied = np.partition(hits, 1, axis=0)[1] - t <= .020
        use = (np.isfinite(ranges) & np.isfinite(t) & ~tied
               & (np.abs(ranges - t) < .065)
               & (np.minimum(tangent - lower, upper - tangent) > .040)
               & (np.abs(np.where(vertical, u, v)) > .10))
    return use, face, vertical, level


def _residual(p, x, y, vertical, level):
    c, s = math.cos(p[2]), math.sin(p[2])
    dx, dy = c*x - s*y, s*x + c*y
    r = np.where(vertical, p[0] + dx, p[1] + dy) - level
    j = np.column_stack((vertical, ~vertical, np.where(vertical, -dy, dx)))
    return r, j, np.where(vertical, dy, dx)


def _support(mask, vertical, tangent, face, cols, j, rays):
    counts = (int(np.count_nonzero(mask & vertical)), int(np.count_nonzero(mask & ~vertical)))
    if min(counts) < 8:
        raise WallFitRejected('insufficient_orthogonal_wall_returns')
    for orientation in (vertical, ~vertical):
        a = mask & orientation
        if (np.ptp(tangent[a]) < .20
                or max(np.ptp(axis[cols[a]]) for axis in rays) < .10):
            raise WallFitRejected('insufficient_wall_span')
    boxes = tuple(int(x) for x in np.unique(face[mask] // 4))
    singular = np.linalg.svd(j[mask], compute_uv=False)
    if len(boxes) < 3 or singular[-1] < 1.4 or singular[0] > 50*singular[-1]:
        raise WallFitRejected('wall_fit_underconstrained')
    return counts, boxes, float(singular[-1])


def _fit(seed, ranges, rays):
    use, face, vertical, level = _associate(seed, ranges, rays)
    columns = np.flatnonzero(use)
    x, y = -.06 + ranges[use]*rays[0][use], ranges[use]*rays[1][use]
    face, vertical, level = face[use], vertical[use], level[use]
    p = seed.copy()
    for limit in (.035, .012, .008, .008):
        residual, j, tangent = _residual(p, x, y, vertical, level)
        keep = np.abs(residual) < limit
        _support(keep, vertical, tangent, face, columns, j, rays)
        d = np.linalg.lstsq(j[keep], -residual[keep], rcond=None)[0]
        p += d
        if _gap(p, seed, _PRIOR_XY, _PRIOR_YAW):
            raise WallFitRejected('wall_fit_outside_prior')
    if np.linalg.norm(d[:2]) > .0015 or abs(d[2]) > .001:
        raise WallFitRejected('wall_fit_not_converged')
    return p


def qualify_native_wall_row(row, wheel, amcl, *, asof_sim_ns, asof_ingress_ns,
                            pixel_angles=False, left=False, docking=False, transport=False,
                            multi_bay=False):
    """Propose at a real shared stamp; never interpolate, restamp or fall back.

    wheel is the same-stamp corrected passive center in map coordinates using
    the fixed authored spawn (not a rebased odom sample). AMCL is an independent
    measured prior, not an answer. Associations that change with either prior
    cannot add support to the final fit. Thresholds are diagnostic limits,
    not physical accuracy claims; judge an out-of-sample native audit separately.
    """
    if (row.frame_id != 'lidar_link' or not math.isfinite(row.step_rad)
            or not math.isclose(row.step_rad, STEP, rel_tol=1e-7, abs_tol=1e-10)
            or not isinstance(row.ranges_f32le_b64, str) or len(row.ranges_f32le_b64) != 1920):
        raise WallFitRejected('bad_native_wall_profile')
    clocks = (row.stamp_ns, wheel.stamp_ns, amcl.stamp_ns, row.ingress_ns,
              wheel.ingress_ns, amcl.ingress_ns, asof_sim_ns, asof_ingress_ns)
    if not all(type(t) is int and t > 0 for t in clocks):
        raise WallFitRejected('bad_original_wall_clock')
    if (row.stamp_ns != wheel.stamp_ns or row.stamp_ns != amcl.stamp_ns
            or not 0 <= asof_sim_ns - row.stamp_ns < _MAX_AGE_NS
            or not all(0 <= asof_ingress_ns - t < _MAX_AGE_NS for t in clocks[3:6])
            or amcl.ingress_ns < row.ingress_ns):
        raise WallFitRejected('unjoined_or_stale_wall_observation')
    try:
        ranges = np.frombuffer(b64decode(row.ranges_f32le_b64, validate=True), dtype='<f4')
        if (ranges.size != 360
                or not np.all(np.isposinf(ranges) | ((ranges >= .17) & (ranges <= 9.)))):
            raise ValueError
    except ValueError as exc:
        raise WallFitRejected('bad_native_wall_ranges') from exc
    ranges = ranges[1:-1]
    a, b = (_pose(value, left=left, docking=docking, transport=transport, multi_bay=multi_bay)
            for value in (wheel, amcl))
    if _gap(a, b, _PRIOR_XY, _PRIOR_YAW):
        raise WallFitRejected('wall_priors_disagree')
    # Only the direction changes, never the original distance, native column,
    # timestamp or support thresholds. Use one geometry for both independent fits.
    rays = PIXEL if pixel_angles else NATIVE
    p, q = _fit(a, ranges, rays), _fit(b, ranges, rays)
    if _gap(p, q, .003, .003):
        raise WallFitRejected('wall_fit_ambiguous')
    v, face, vertical, level = _associate(p, ranges, rays)
    u, f, _, _ = _associate(a, ranges, rays)
    w, g, _, _ = _associate(b, ranges, rays)
    z, h, _, _ = _associate(q, ranges, rays)
    shared = v & u & w & z & (face == f) & (face == g) & (face == h)
    cols = np.flatnonzero(shared)
    vertical, level, face = vertical[shared], level[shared], face[shared]
    x, y = -.06 + ranges[shared]*rays[0][shared], ranges[shared]*rays[1][shared]
    r, j, tangent = _residual(p, x, y, vertical, level)
    r2, _, _ = _residual(q, x, y, vertical, level)
    keep = (np.abs(r) < .008) & (np.abs(r2) < .008)
    votes, boxes, sigma = _support(keep, vertical, tangent, face, cols, j, rays)
    residuals = np.abs(r[keep])
    median = float(np.median(residuals))
    if median > .003:
        raise WallFitRejected('wall_fit_large_residual')
    if transport:
        # The westbound return crosses the +/-pi seam during the fit.
        p[2] = math.remainder(p[2], math.tau)
    return WallProposal(row.stamp_ns, row.ingress_ns, tuple(map(float, p)), votes, boxes,
                        median, float(np.max(residuals)), sigma)
