"""Measure a local floor plane from the original stock 16-ring lidar.

Rings 0 and 1 hit the floor roughly 1.1 m and 1.4 m from lidar_link. The
station lies between the observed patches on the authored continuous floor.
This estimates its height, not whether the load has landed or the zone is free.
"""
from dataclasses import dataclass
import math

import numpy as np

from m1_manipulation import Station, fit_floor, require
from m1_rack_rays import AZIMUTH, ELEVATION, PIXEL, SLOPE, STEP


@dataclass(frozen=True)
class Floor:
    stamp_ns: int
    floor_z: float
    counts: tuple
    heights: tuple

    def station(self, base_xyyaw, box_xyyaw=None):
        """Bind measurements from this same stopped observation in base_footprint."""
        return Station(self.stamp_ns, tuple(base_xyyaw), self.floor_z,
                       None if box_xyyaw is None else tuple(box_xyyaw))


def _patch(raw, ring, *, station=True, outer=False):
    # PointCloud2 encodes the range along each nominal ray. Recover the
    # rendered direction, retaining the original Euclidean measurement.
    d = np.linalg.norm(raw, axis=1)
    valid = np.isfinite(d) & (d >= .17) & (d <= 9.)
    x, y, z = raw[valid].T
    require(np.all(abs(np.arctan2(y, x)-AZIMUTH[valid]) <= 1e-4)
            and np.all(abs(np.arctan2(z, np.hypot(x, y))-ELEVATION[ring]) <= 1e-4),
            'floor_invalid_native_ray')
    slope = SLOPE[ring]
    radius = np.where(valid, d, 0.) / np.hypot(1., slope)
    height = .40 + radius*slope
    # Remove edges of occlusions BEFORE fitting. Each selected floor sample
    # must have both native neighbours within 1 mm and inside the floor band.
    near = valid & (abs(height) <= .010)
    pair = near[1:] & near[:-1] & (abs(np.diff(height)) <= .001)
    inside = np.r_[False, pair[1:] & pair[:-1], False]
    require(inside.sum() >= 30 and 4*inside.sum() >= 3*near.sum(),
            'floor_insufficient_contiguous_samples')
    x = (radius*PIXEL[0]-.06)[inside]
    y = (radius*PIXEL[1])[inside]
    if station:
        if outer:
            require(all(np.count_nonzero((x-.445)*a > .10) >= 3 for a in (-1, 1)),
                    'floor_not_surrounding_station')
        else:
            require(all(np.count_nonzero(((x-.445)*a > .10) & (y*b > .10)) >= 3
                        for a in (-1, 1) for b in (-1, 1)), 'floor_not_surrounding_station')
    return np.column_stack((x, y, height[inside]))


def measure_floor(frame, *, outer=False):
    """Accept one RackCloud.from_message() frame. Never use simulator poses."""
    row = frame.row
    require(row.frame_id == 'lidar_link' and row.stamp_ns > 0 and row.ingress_ns > 0
            and math.isclose(row.step_rad, STEP, rel_tol=1e-7)
            and frame.xyz.shape == (16, 360, 3), 'floor_unexpected_cloud')
    # Omit both representations of the seam. The two fits must independently
    # meet every tilt, support and max-residual test and agree at the cup.
    patches = [_patch(frame.xyz[i, 1:-1], i, outer=outer) for i in (0, 1)]
    levels = tuple(map(fit_floor, patches))
    require(abs(levels[0]-levels[1]) <= .001, 'floor_inconsistent_rings')
    return Floor(row.stamp_ns, fit_floor(np.vstack(patches)), tuple(map(len, patches)), levels)


if __name__ == '__main__':
    import argparse
    from collections import Counter
    import json
    from pathlib import Path

    from replay_m1_rack import ring_frames

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_ring_cloud', type=Path)
    accepted, rejected = [], Counter()
    for _, frame in ring_frames(parser.parse_args().native_ring_cloud.read_bytes()):
        try:
            accepted.append(measure_floor(frame))
        except ValueError as error:
            rejected[str(error)] += 1
    report = dict(accepted=len(accepted), rejected=rejected)
    if accepted:
        levels = [sample.floor_z for sample in accepted]
        report.update(min_floor_z_m=min(levels), max_floor_z_m=max(levels),
                      min_counts=np.min([s.counts for s in accepted], axis=0).tolist(),
                      max_ring_difference_m=max(abs(a-b) for a, b in
                                                (s.heights for s in accepted)))
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(0 if accepted and not rejected else 1)


def carry_tilt(frame, *, outer=False):
    """Check the level-base assumption on low lidar rings during transport."""
    # The moving arm need not be above a drop station. Require spatially
    # dispersed floor samples and a well-conditioned plane on each ring.
    planes = []
    for i in (0, 1):
        x, y, z = _patch(frame.xyz[i, 1:-1], i, station=False).T
        a = np.column_stack((x, y, np.ones_like(x)))
        # A turn can move a box edge across adjacent GPU pixels. Only
        # fit the dominant floor surface, never reuse rejected rays as
        # clearance evidence. Drop stations keep the full-patch test.
        initial = np.linalg.lstsq(a, z, rcond=None)[0]
        keep = abs(z-a@initial) <= .001
        minimum = max(30, (.80 if outer else .95)*len(z))
        if keep.sum() < minimum:
            keep = abs(z-np.median(z)) <= .0015
        require(keep.sum() >= minimum, 'carry_floor_mixed_surfaces')
        plane, _, rank, singular = np.linalg.lstsq(a[keep], z[keep], rcond=None)
        if outer:
            require(np.max(abs(z[keep]-a[keep]@plane)) <= .002, 'carry_floor_tilt')
        else:
            # The seed selects points for the fit. Certify the resulting
            # plane against the original patch, including its support geometry.
            support = abs(z-a@plane) <= .001
            require(support.sum() >= minimum, 'carry_floor_mixed_surfaces')
            singular = np.linalg.svd(a[support], compute_uv=False)
        cond_limit = 25 if outer else 8
        require(rank == 3 and singular[0] < cond_limit*singular[-1]
                and abs(plane[2]) <= .01 and np.linalg.norm(plane[:2]) <= .005, 'carry_floor_tilt')
        planes.append(plane)
    require(np.linalg.norm(planes[0]-planes[1]) <= .001, 'carry_floor_disagreement')
    return float(max(np.linalg.norm(p[:2]) for p in planes))
