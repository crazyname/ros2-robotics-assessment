"""Local straight docking at a confirmed front box. No independent writer."""
from math import dist, isfinite
from time import monotonic, monotonic_ns

from m1_navigation import require, wrap

MS = 1_000_000


class Dock:
    """Short visual advances separated by a new measured stop and RGB-D lock."""
    def __init__(self, node, view, rows):
        self.node = node
        self.view = view
        self.anchor = node.local_map_point(rows[-1]['pose'], rows[-1]['point'])
        self.floor = rows[-1]['rgb_ns']
        self.start = node.guard()[1]
        self.deadline = monotonic()+120.
        self.interrupted = False
        self.used = None
        require(node.local_mode in ('dock', 'pick', 'deliver', 'deliver_all') and node.summary['visual_lock']
                and node.camera_holding and node.zero and node.passive_motion is None
                and len(rows) == 3 and abs(view[2]) < .001
                and abs(self.anchor[1]-view[1]) < .010
                and .70 < self.anchor[0]-view[0] < .74, 'dock_initial_geometry')
        self.start_wheel = node.local_wheel_sample()[2]

    def check(self, pose):
        n = self.node
        require(monotonic() < self.deadline and n.detector_ready()
                and n.stationary_face_camera_ready(), 'dock_source_lost')
        # Measured STOW, straight only. The foremost stock body/arm point
        # lies inside x=.285 for |heading|<.01. The target face stays ahead
        # by >50 mm even at timeout. No angular sweep near the box.
        travel = pose[0]-self.start[0]
        wheels = n.local_wheel_sample()[2]
        # Unwrapped position feedback from the original four wheel joints.
        delta = [(b-a)*.070 for a,b in zip(self.start_wheel,wheels,strict=True)]
        require(-.003 <= travel <= .300 and abs(pose[1]-self.view[1]) <= .008
                and abs(wrap(pose[2])) <= .010 and max(abs(t-travel) for t in delta) < .012
                and self.anchor[0]-pose[0] > .435 and pose[0] <= .860,
                'dock_swept_corridor')
        return travel

    def verify_command(self, v, w):
        n = self.node
        require(n.local_phase == 'forward' and 0 < v <= .012 and w == 0.
                and self.used and n.local_moving_join(self.anchor,self.floor) == self.used
                and n.local_fixes[n.pair[0]][3] > .42, 'dock_motion_veto')
        self.check(n.pair[2])

    def advance(self, optical):
        n = self.node
        self.floor = optical[2]['rgb_ns']
        initial = self.check(n.guard()[1])
        last = 0
        self.interrupted = False
        self.used = None
        n.camera_holding = False
        n.local_phase = 'forward'
        n.zero = None
        n.write()

        def move():
            nonlocal last
            if self.interrupted:
                return True
            stamp, pose, _ = n.guard()
            now = monotonic_ns()
            if (now-n.last_write >= 150*MS or (self.used and
                    (n.sim-self.used[0] >= 225*MS or now-min(self.used[2],*self.used[4:]) >= 225*MS))):
                n.record('dock_brake_for_relock', stamp=stamp, last_rgb=self.used and self.used[0])
                return True
            if last == stamp:
                return False
            if not n.targets:
                n.record('dock_brake_target_lost', stamp=stamp)
                return True
            identity = n.local_moving_join(self.anchor,self.floor,used=self.used)
            if identity is None or identity == self.used:
                return False
            if (last and stamp-last >= 120*MS) or not n.rack_probe.current(stamp, monotonic_ns()+4*MS):
                return True
            travel = self.check(pose)
            p = n.targets[-1][1]
            world = n.local_map_point(n.local_fixes[identity[0]][2], p)
            require(dist(world,self.anchor) < .012 and abs(p[1]) < .012,
                    'dock_inconsistent_box')
            remain = world[0]-pose[0]-.445
            if remain <= .002 or travel-initial >= .038:
                return True
            self.used = identity
            n.write(min(.012,remain*1.5), 0., passive_deadline=n.last_write+180*MS)
            n.record('dock_advance', stamp=stamp, rgb_ns=identity[0], remaining_m=remain,
                     travel_m=travel, pose=pose)
            last = stamp
            return False

        try:
            n.wait_for(move, 6., 'dock_step_timeout')
            # A withdrawn command can already have a zero in flight.
            # Retain its limiter edge and prove standstill from the wheels.
            # wait_local_lock separately requires three post-stop fresh fixes.
            if n.zero is None:
                n.begin_stop()
            proof = n.stop(renewing=True)
        finally:
            n.write()
            n.local_phase = None
            n.camera_holding = True
        return proof

    def run(self, proof):
        n = self.node
        step = stalled = 0
        best = 0.
        while monotonic() < self.deadline:
            optical = n.wait_local_lock(proof, self.anchor)
            world, fix, row, point, _, _ = optical
            travel = self.check(fix[2])
            # Count failed attempts separately from productive short advances.
            # The absolute deadline and 300 mm travel cap still apply to all.
            if travel >= best+.001:
                best, stalled = travel, 0
            else:
                stalled += 1
            require(dist(world, self.anchor) < .012 and abs(point[1]) < .008,
                    'dock_lateral_or_identity')
            n.record('dock_held', step=step, point=point, pose=fix[2], stamp=fix[0])
            if abs(point[0]-.445) <= .004:
                yaw = row.get('box_yaw_rad')
                require(yaw is not None and isfinite(yaw) and abs(yaw)<.05, 'dock_unobserved_yaw')
                n.summary.update(docked=True, box_pose=[*point[:2],yaw], dock_stamp=fix[0])
                return proof
            require(point[0] > .445, 'dock_range')
            require(stalled < 6, 'dock_stalled')
            proof = self.advance(optical)
            step += 1
        raise RuntimeError('dock_timeout')
