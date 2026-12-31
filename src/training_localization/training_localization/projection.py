"""ROS-independent projection of the stock, horizontally mounted training lidar."""

import math

import numpy as np


BINS = 360
INCREMENT = 2.0 * math.pi / BINS
RANGE_MIN = 0.17
RANGE_MAX = 9.0
NATIVE_LIDAR_COLUMNS, NATIVE_LIDAR_RINGS = 360, 16
NATIVE_WALL_INCREMENT = 2.0*math.pi/(NATIVE_LIDAR_COLUMNS-1)

# Absolute floor slack only for near-zero AMCL X/Y (m²) and yaw (rad²)
# variances. Uniform-particle summation can produce about -1.05e-13 at
# rest. Do not change the message, scale this by magnitude, or pad the caps.
AMCL_VARIANCE_ROUNDOFF = 512 * math.ulp(1.0)


def xyz_array(cloud):
    """Read organized or flat FLOAT32 clouds, including row padding + endianness."""
    fields = {f.name: f for f in cloud.fields}
    offsets = []
    for name in 'xyz':
        field = fields.get(name)
        if (field is None or field.count != 1 or field.datatype != 7
                or field.offset < 0 or field.offset + 4 > cloud.point_step):
            raise ValueError('invalid_xyz')
        offsets.append(field.offset)
    if (min(cloud.width, cloud.height) < 1
            or min(np.diff(sorted(offsets))) < 4
            or cloud.row_step < cloud.width * cloud.point_step
            or len(cloud.data) != cloud.height * cloud.row_step):
        raise ValueError('invalid_layout')
    dtype = np.dtype(dict(names=list('xyz'), offsets=offsets,
                          formats=['>f4' if cloud.is_bigendian else '<f4'] * 3,
                          itemsize=cloud.point_step))
    points = np.ndarray((cloud.height, cloud.width), dtype=dtype, buffer=cloud.data,
                        strides=(cloud.row_step, cloud.point_step))
    return np.column_stack([points[k].ravel() for k in 'xyz']).astype(float)


def check_extrinsics(translation, quaternion):
    # Only the supplied robot is supported. Never project a tilted custom scanner
    # as if it were level. The optical origin stays in lidar_link, NOT base.
    if (not np.allclose(translation, [-0.06, 0, 0.40], atol=1e-4, rtol=0)
            or not np.allclose(np.abs(quaternion), [0, 0, 0, 1], atol=1e-4, rtol=0)):
        raise ValueError('unsupported_lidar_mount')


def project(points, translation, *, native_wall_angles=False):
    """Keep the old nav scan; optionally preserve exact stock wall-ray columns."""
    finite = np.isfinite(points).all(axis=1)
    if native_wall_angles:
        if points.shape != (NATIVE_LIDAR_COLUMNS*NATIVE_LIDAR_RINGS,3):
            raise ValueError('native_wall_layout')
        columns = np.tile(np.arange(NATIVE_LIDAR_COLUMNS),NATIVE_LIDAR_RINGS)[finite]
    points = points[finite]
    x, y, _ = points.T
    bx, by, height = (points + translation).T
    radius = np.hypot(x, y)
    # Body including wheels and camera with small padding, plus the swept
    # envelope of the arm near its pivot. False negatives inside this mask
    # are unknown space, not proof of clearance.
    body = (np.abs(bx) <= 0.29) & (np.abs(by) <= 0.19)
    arm = (np.hypot(bx - 0.227, by) <= 0.43) & (height >= 0.23)
    valid = ((radius >= RANGE_MIN) & (radius <= RANGE_MAX)
             & (height >= 0.05) & (height <= 0.61) & ~body & ~arm)
    azimuth = np.arctan2(y,x)
    bins = np.rint((azimuth + math.pi) / INCREMENT).astype(int) % BINS
    walls = valid & (height >= .26)

    def nearest(mask, indices=bins):
        result = np.full(BINS, np.inf)
        np.minimum.at(result, indices[mask], radius[mask])
        return result

    if native_wall_angles:
        # Gazebo's 360 stock columns include both ±pi, hence 359 intervals.
        # A wrong organization/frame may not be treated as wall evidence.
        expected = -math.pi+columns[valid]*NATIVE_WALL_INCREMENT
        delta = azimuth[valid]-expected
        if np.any(np.abs(np.arctan2(np.sin(delta),np.cos(delta))) > 1e-4):
            raise ValueError('native_wall_azimuth')
        return nearest(valid),nearest(walls,columns)
    return nearest(valid),nearest(walls)


def localization_error(now, scan_stamp, pose_stamp, covariance, max_age,
                       max_xy_std, max_yaw_std):
    """All stamps are simulation seconds. Return a reason, or None on success."""
    if not all(math.isfinite(t) and t > 0 for t in (now, scan_stamp, pose_stamp)):
        return 'waiting_for_inputs'
    if not 0 <= now - scan_stamp <= max_age:
        return 'stale_scan'
    if not 0 <= now - pose_stamp <= max_age or pose_stamp > scan_stamp:
        return 'stale_pose'
    if len(covariance) != 36 or not all(map(math.isfinite, covariance)):
        return 'invalid_covariance'
    for idx, limit in ((0, max_xy_std), (7, max_xy_std), (35, max_yaw_std)):
        if not -AMCL_VARIANCE_ROUNDOFF <= covariance[idx] <= limit ** 2:
            return 'uncertain_pose'
    return None
