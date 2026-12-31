"""First-bay wall advisory from one stock PointCloud2. No ROS or motion output."""
from base64 import b64encode
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

from m1_neighbor_support import supplement_native_ranges
from m1_wall_fit_advisory import NativeWallRow, WallFitRejected, qualify_native_wall_row

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/training_localization'))
from training_localization.projection import (NATIVE_WALL_INCREMENT, project, xyz_array)


@dataclass(frozen=True)
class RackCloud:
    """Keep native columns and ring membership until both pose priors arrive."""
    row: NativeWallRow
    xyz: np.ndarray
    high: np.ndarray

    @classmethod
    def from_message(cls, cloud, ingress_ns):
        time = cloud.header.stamp
        stamp = time.sec * 10**9 + time.nanosec
        if (cloud.header.frame_id != 'lidar_link' or (cloud.height, cloud.width) != (16, 360)
                or not 0 <= time.nanosec < 10**9 or stamp <= 0):
            raise WallFitRejected('unexpected_rack_cloud')
        fields = {f.name: f for f in cloud.fields}
        ring = fields.get('ring')
        if (len(fields) != len(cloud.fields) or ring is None or ring.datatype != 4
                or ring.count != 1 or not 0 <= ring.offset <= cloud.point_step - 2
                or any(k in fields and fields[k].offset-2 < ring.offset < fields[k].offset+4
                       for k in 'xyz')):
            raise WallFitRejected('unexpected_ring_field')
        points = xyz_array(cloud)
        indices = np.ndarray((16, 360), dtype='>u2' if cloud.is_bigendian else '<u2',
                             buffer=cloud.data, offset=ring.offset,
                             strides=(cloud.row_step, cloud.point_step))
        if not np.all(indices == np.arange(16)[:, None]):
            raise WallFitRejected('unexpected_ring_order')
        _, walls = project(points, (-.06, 0., .40), native_wall_angles=True)
        high = walls.astype('<f4')
        high.flags.writeable = points.flags.writeable = False
        row = NativeWallRow(stamp, ingress_ns, 'lidar_link', NATIVE_WALL_INCREMENT,
                            b64encode(high).decode('ascii'))
        return cls(row, points.reshape(16, 360, 3), high)

    def propose(self, wheel, amcl, *, asof_sim_ns, asof_ingress_ns, pixel_angles=True, left=False,
                docking=False, multi_bay=False):
        """Consume only measured returns. Apply the existing fit once, even on rejection."""
        if self.row.stamp_ns != wheel.stamp_ns or self.row.stamp_ns != amcl.stamp_ns:
            raise WallFitRejected('unjoined_or_stale_wall_observation')
        ranges = supplement_native_ranges(*np.moveaxis(self.xyz, -1, 0), self.high,
                                          wheel.map_xyyaw, amcl.map_xyyaw,
                                          pixel_angles=pixel_angles)
        measured = np.isfinite(self.high)
        if not np.array_equal(ranges[measured], self.high[measured]):
            raise WallFitRejected('original_wall_return_changed')
        row = replace(self.row, ranges_f32le_b64=b64encode(ranges).decode('ascii'))
        return qualify_native_wall_row(row, wheel, amcl, asof_sim_ns=asof_sim_ns,
                                       asof_ingress_ns=asof_ingress_ns, pixel_angles=pixel_angles,
                                       left=left, docking=docking, multi_bay=multi_bay)
