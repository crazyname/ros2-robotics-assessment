"""Offline high-wall visibility at stock, empty, stowed first-rack poses.

Estimate the directional support of the native wall fit for route selection.
Never a scan source, localization fallback, obstacle check or motion permit.
"""

import numpy as np

from m1_rack_rays import ELEVATION, NATIVE, PIXEL, SLOPE
from m1_wall_fit_advisory import _BOXES
from p12_plan import walls_and_bars


_U, _V = NATIVE

# Stock STOW near-return silhouette (horizontal range < .37 m) in native,
# zero-based, inclusive columns. Calibrated on the original 25.0 s packet
# from rack-rings-50255587647 before the weak bend. Camera post at 194..200.
_ARM = ((176, 183), (176, 183), (176, 183), (176, 186),
        (179, 189), (182, 191), (184, 193), (186, 193),
        (181, 190), (176, 190), (171, 184), (164, 177),
        (152, 188), (149, 165), (150, 159), (0, 0))
_HEIGHT = .40


def _intersect(x, y, u, v, *, association):
    """First XY hit on physical walls only. Optionally apply fit face guards."""
    nearest = np.full_like(u, np.inf)
    if association:
        second = nearest.copy()
        x_normal = np.zeros_like(u, dtype=bool)
        interior = np.zeros_like(x_normal)
    with np.errstate(divide='ignore', invalid='ignore'):
        for xmin, xmax, ymin, ymax in _BOXES:
            ax, bx = (xmin - x) / u, (xmax - x) / u
            ay, by = (ymin - y) / v, (ymax - y) / v
            tx, ty = np.minimum(ax, bx), np.minimum(ay, by)
            near = np.maximum(tx, ty)
            far = np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
            t = np.where((near >= .17) & (near <= far), near, np.inf)
            if association:
                nearer = t < nearest
                second = np.minimum(second, np.maximum(nearest, t))
                vertical = tx >= ty
                x_normal = np.where(nearer, vertical, x_normal)
                px, py = x + t*u, y + t*v
                inside = np.where(vertical, (ymin+.040 < py) & (py < ymax-.040),
                                  (xmin+.040 < px) & (px < xmax-.040))
                interior = np.where(nearer, inside, interior)
            nearest = np.minimum(nearest, t)
        if association:
            incidence = abs(np.where(x_normal, u, v))
            valid = interior & (second-nearest > .020) & (incidence > .10)
            return nearest, valid, x_normal, incidence
    return nearest


class WallVisibility:
    """Batched map-frame base poses, using the same room as the wall fit."""

    def __init__(self, cfg):
        walls = []
        for name, (x, y), (w, h), _ in walls_and_bars(cfg, cfg['bar_gap']):
            if not name.startswith('bar_'):
                walls.append((x-w/2, x+w/2, y-h/2, y+h/2))
        # A ray from .40 m to a high wall clears stock boxes, bars and labels.
        if (not np.allclose(walls, _BOXES, atol=1e-9, rtol=0)
                or cfg['wall_height'] != .6 or max(cfg['bar_height'], cfg['box_size']) > .20):
            raise ValueError('unsupported_stock_wall_scene')
        self.u, self.v = PIXEL
        slope = SLOPE
        # Objects are drawn at the pixel angle but the returned Euclidean
        # distance is encoded at the nominal beam angle in PointCloud2.
        # Precompute each beam's usable XY distance before the height cut.
        angle = ELEVATION[:, None]
        scale = np.hypot(1., slope)
        self.radius_factor = scale * np.cos(angle)
        limit = np.where(slope > 0, (cfg['wall_height'] - _HEIGHT) / slope, np.inf)
        z = scale * np.sin(angle)
        limit = np.minimum(limit, np.where(z > 0, (.61-_HEIGHT)/z, (.26-_HEIGHT)/z))
        columns = np.arange(1, 359)
        lo, hi = np.array(_ARM).T
        near = (columns >= lo[:, None]) & (columns <= hi[:, None])
        near[:13, 193:200] = True
        self.limit = np.where(near, 0., limit)

    def _ranges(self, x, y, c, s):
        t = _intersect(x, y, c*self.u-s*self.v, s*self.u+c*self.v, association=False)
        ranges = np.full_like(t, np.inf)
        for limit, factor in zip(self.limit, self.radius_factor):
            np.minimum(ranges, t*factor, where=t <= limit, out=ranges)
        # Same high-wall masks as training_localization.projection.project.
        bx, by = ranges*_U-.06, ranges*_V
        body = (abs(bx) <= .29) & (abs(by) <= .19)
        arm = (bx-.227)**2 + by**2 <= .43**2
        return np.where((ranges >= .17) & (ranges <= 9.) & ~body & ~arm, ranges, np.inf)

    def _batch(self, poses, *, counts):
        x, y, yaw = poses.T[:, :, None]
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = x-.06*c, y-.06*s
        ranges = self._ranges(x, y, c, s)
        if not counts:
            return np.pad(ranges, ((0, 0), (1, 1)), constant_values=np.inf)
        t, valid, x_normal, incidence = _intersect(
            x, y, c*_U-s*_V, s*_U+c*_V, association=True)
        with np.errstate(invalid='ignore'):
            dr = abs(ranges-t)
            valid &= (dr < .065) & (dr*incidence < .008)
        return np.column_stack(((valid & x_normal).sum(axis=1),
                                (valid & ~x_normal).sum(axis=1)))

    def _predict(self, poses, *, counts):
        poses = np.asarray(poses, dtype=float)
        if poses.ndim != 2 or poses.shape[1] != 3 or not np.isfinite(poses).all():
            raise ValueError('expected_finite_base_poses')
        result = np.empty((len(poses), 2 if counts else 360), dtype=int if counts else float)
        for i in range(0, len(poses), 256):
            result[i:i+256] = self._batch(poses[i:i+256], counts=counts)
        return result

    def predict_ranges(self, poses):
        """Synthetic high-wall ranges, shape (N, 360), both seam rays set to infinity."""
        return self._predict(poses, counts=False)

    def counts(self, poses):
        """Predict (X, Y) inlier counts per (base x, y, yaw), excluding both seam rays.

        Eight per axis is necessary, never sufficient. This scores residuals at
        the planned pose, without estimating the two live priors or their fit.
        """
        return self._predict(poses, counts=True)
