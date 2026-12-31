"""Observe the M1 wall estimator using original ROS packets, without publishing."""
from collections import Counter
from time import monotonic_ns

from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

from m1_navigation import require
from m1_rack_cloud import RackCloud
from m1_transport_wall import transport_wall
from m1_wall_fit_advisory import OriginalPose, WallFitRejected


class LiveWall:
    def __init__(self, mission):
        self.node = mission
        self.clouds = {}
        self.results = {}
        self.deadline = 0
        self.subscription = mission.create_subscription(
            PointCloud2, '/training/lidar/points', self.cloud, qos_profile_sensor_data)

    def cloud(self, msg):
        frame = RackCloud.from_message(msg, monotonic_ns())
        stamp = frame.row.stamp_ns
        require(not self.clouds or stamp > max(self.clouds), 'unordered_rack_cloud')
        self.clouds[stamp] = frame
        if len(self.clouds) > 4:
            del self.clouds[min(self.clouds)]

    def observe(self, stamp, pose, received):
        node = self.node
        frame = self.clouds.get(stamp)
        witness = node.passive_match(exact_stamp=stamp)
        now = monotonic_ns()
        try:
            if frame is None:
                raise WallFitRejected('no_exact_cloud')
            if witness is None:
                raise WallFitRejected('no_exact_wheel')
            row, _, tf, _ = witness
            x, y, yaw = tf[2]
            wheel = OriginalPose(stamp, row['joint_rx_ns'], (x-.4, y, yaw))
            amcl = OriginalPose(stamp, received, pose)
            transport = getattr(node, 'transport', None)
            if transport is not None:
                fix = transport_wall(frame, wheel, amcl, transport.plan,
                                     asof_sim_ns=node.sim, asof_ingress_ns=now)
            else:
                fix = frame.propose(wheel, amcl, asof_sim_ns=node.sim, asof_ingress_ns=now,
                                    left=node.local_mode in ('search', 'dock', 'pick', 'deliver', 'deliver_all'),
                                    docking=node.docking is not None,
                                    multi_bay=getattr(node, 'multi_bay', False))
            end = monotonic_ns()
            if (end - min(received, frame.row.ingress_ns) >= 120_000_000
                    or not node.passive_fresh(witness, end)):
                raise WallFitRejected('expired_during_fit')
        except WallFitRejected as exc:
            self.results[stamp] = str(exc)
            node.record('wall_rejected', stamp=stamp, reason=str(exc),
                        wheel_stamps=[item[0] for item in node.local_wheel_angles])
            return
        self.results[stamp] = fix
        self.deadline = min(node.passive_wall_deadline(witness),
                            min(received, frame.row.ingress_ns) + 118_000_000)
        node.record('wall_candidate', stamp=stamp, pose=fix.map_xyyaw, support=fix.inliers_xy,
                    fit_ns=end-now, cloud_rx_ns=frame.row.ingress_ns, pose_rx_ns=received,
                    witness=node.passive_evidence(witness))

    def current(self, stamp, now):
        return (stamp in self.results and not isinstance(self.results[stamp], str)
                and 0 <= self.node.sim-stamp < 120_000_000 and now < self.deadline
                and self.node.endpoint('/training/lidar/points', 'lidar_bridge',
                                       'sensor_msgs/msg/PointCloud2'))

    def check_stationary(self):
        node = self.node
        node.camera_holding = True
        require(node.endpoint('/training/lidar/points', 'lidar_bridge',
                              'sensor_msgs/msg/PointCloud2'), 'unbound_rack_lidar')
        self.results.clear()
        node.wait_for(lambda: len(self.results) >= 120, 40., 'stationary_samples_timeout')
        stamps = [t for t, value in self.results.items() if not isinstance(value, str)]
        failures = Counter(v for v in self.results.values() if isinstance(v, str))
        gap = max((b-a for a, b in zip(stamps, stamps[1:])), default=None)
        node.summary.update(scope='stationary_live_wall', pairs=len(self.results),
                            solved=len(stamps), rejected=failures, worst_gap_ns=gap)
        require(not failures and gap is not None and gap < 120_000_000,
                'incomplete_stationary_localization')
