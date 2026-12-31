"""Dormant stock M1 passive odometry hypothesis; no ROS or command output.

The coordinator supplies the actual authored Gazebo spawn to AMCL and binds
the sole stock joint/clock publishers. A scored Gazebo pose is never an input.
Do not mount this module until fixed-parameter blind runs pass.
"""
from dataclasses import dataclass
from math import cos, isfinite, pi, remainder, sin, tau

WHEEL_ORDER = ("front_left_wheel_joint", "rear_left_wheel_joint",
               "front_right_wheel_joint", "rear_right_wheel_joint")
RADIUS_M, TRACK_M, FORWARD_PIVOT_M = .070, .340, .185
MAX_AGE_NS = 120_000_000
MAX_RATE_RAD_S, ANGLE_SLACK_RAD = 1.5, .012


class PassiveOdomFault(ValueError):
    pass


def _need(ok, reason):
    if not ok:
        raise PassiveOdomFault(reason)


def _positive(value):
    return type(value) is int and value > 0


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _gid(value):
    return type(value) is bytes and len(value) in (16, 24) and any(value)


@dataclass(frozen=True)
class Stamp:
    sim_ns: int
    first_rx_ns: int


@dataclass(frozen=True)
class WheelFrame:
    # Exactly one actual /joint_states message; never join individual wheels.
    stamp: Stamp
    names: tuple
    positions: tuple
    velocities: tuple


@dataclass(frozen=True)
class Estimate:
    stamp: Stamp
    base_x: float
    base_y: float
    base_yaw: float


def _increment(before, after, dt):
    raw = after - before
    bound = MAX_RATE_RAD_S * dt + ANGLE_SLACK_RAD
    if abs(raw) <= bound:
        return raw
    # Accept an ordinary principal-angle crossing only. Never hide a large
    # unwrapped position jump by taking arbitrarily many turns modulo 2pi.
    if abs(before) <= pi and abs(after) <= pi and before * after < 0:
        delta = remainder(raw, tau)
        if abs(delta) <= bound:
            return delta
    raise PassiveOdomFault("unbounded_wheel_position_increment")


class PassiveOdom:
    """One startup only. Source loss/reset latches until a new process/run.

    After the parked baseline, call check() on the supervisor watchdog.
    Use ingest() on each new wheel frame.
    The caller has to validate the snapshotted singleton graph in the isolated
    domain and pass its current GIDs. These bytes aren't packet authentication.
    Quarantine a joint-before-clock callback at ingress with its original
    timestamps; calling ingest while it is still ahead faults. No restamping.
    """
    def __init__(self, authored_map_spawn, *, joint_gid, clock_gid):
        _need(_gid(joint_gid) and _gid(clock_gid) and joint_gid != clock_gid, "unbound_sources")
        _need(type(authored_map_spawn) is tuple and len(authored_map_spawn) == 3
              and all(map(_finite, authored_map_spawn)) and abs(authored_map_spawn[2]) <= pi,
              "invalid_authored_spawn")
        # Metadata for separate AMCL seeding, never added to odom->base.
        self.authored_map_spawn = authored_map_spawn
        self._joint_gid, self._clock_gid = joint_gid, clock_gid
        self._clock, self._estimate, self._positions = None, None, None
        self._pivot_x, self._pivot_y, self._yaw = FORWARD_PIVOT_M, 0., 0.
        self._now = 0
        self.fault = None

    def _time(self, clock, now, joint_gid, clock_gid):
        _need(self.fault is None, self.fault)
        _need(joint_gid == self._joint_gid and clock_gid == self._clock_gid, "source_replaced_or_lost")
        _need(type(now) is int and now >= self._now and isinstance(clock, Stamp)
              and _positive(clock.sim_ns) and _positive(clock.first_rx_ns)
              and 0 <= now - clock.first_rx_ns < MAX_AGE_NS, "invalid_or_stale_clock")
        if self._clock is not None and clock != self._clock:
            _need(clock.sim_ns > self._clock.sim_ns and clock.first_rx_ns > self._clock.first_rx_ns,
                  "clock_reversed_or_retimestamped")
        self._now, self._clock = now, clock

    def _fresh(self, stamp, clock, now):
        _need(isinstance(stamp, Stamp) and _positive(stamp.sim_ns) and _positive(stamp.first_rx_ns)
              and 0 <= clock.sim_ns - stamp.sim_ns < MAX_AGE_NS
              and 0 <= now - stamp.first_rx_ns < MAX_AGE_NS, "wheel_frame_stale_or_future")

    def check(self, clock, now, *, joint_gid, clock_gid, reset=False):
        """Require current graph/clock and a live original wheel observation."""
        try:
            _need(reset is False, "sim_or_controller_reset")
            self._time(clock, now, joint_gid, clock_gid)
            _need(self._estimate is not None, "no_parked_baseline")
            self._fresh(self._estimate.stamp, clock, now)
            # The return is status only; never publish the old TF again.
        except PassiveOdomFault as exc:
            self.fault = self.fault or str(exc)
            raise

    def ingest(self, frame, clock, now, *, joint_gid, clock_gid, parked=False, reset=False):
        """Return one physical-center estimate at this accepted original stamp."""
        try:
            _need(reset is False, "sim_or_controller_reset")
            self._time(clock, now, joint_gid, clock_gid)
            _need(isinstance(frame, WheelFrame) and type(frame.names) is tuple
                  and type(frame.positions) is tuple and type(frame.velocities) is tuple
                  and len(frame.names) == len(frame.positions) == len(frame.velocities) <= 64
                  and all(type(n) is str for n in frame.names)
                  and len(set(frame.names)) == len(frame.names)
                  and all(n in frame.names for n in WHEEL_ORDER), "bad_joint_frame")
            indices = tuple(frame.names.index(n) for n in WHEEL_ORDER)
            pos = tuple(frame.positions[i] for i in indices)
            rates = tuple(frame.velocities[i] for i in indices)
            _need(all(_finite(x) and abs(x) <= 1e6 for x in pos)
                  and all(_finite(v) and abs(v) <= MAX_RATE_RAD_S for v in rates),
                  "bad_wheel_position_or_rate")
            self._fresh(frame.stamp, clock, now)
            if self._estimate is None:
                _need(parked is True and max(map(abs, rates)) <= .12, "moving_baseline")
                state = Estimate(frame.stamp, 0., 0., 0.)
            else:
                old = self._estimate.stamp
                ds = frame.stamp.sim_ns - old.sim_ns
                dr = frame.stamp.first_rx_ns - old.first_rx_ns
                _need(0 < ds < MAX_AGE_NS and 0 < dr < MAX_AGE_NS,
                      "noncausal_or_missing_wheel_frame")
                lf, lr, rf, rr = (RADIUS_M*_increment(a, b, ds*1e-9)
                                  for a, b in zip(self._positions, pos))
                left, right = (lf+lr)/2, (rf+rr)/2
                d_yaw = (right-left)/TRACK_M
                half = d_yaw/2
                step = (left+right)/2 * (sin(half)/half if half else 1.)
                self._pivot_x += step*cos(self._yaw+half)
                self._pivot_y += step*sin(self._yaw+half)
                self._yaw = remainder(self._yaw+d_yaw, tau)
                state = Estimate(frame.stamp,
                                 self._pivot_x-FORWARD_PIVOT_M*cos(self._yaw),
                                 self._pivot_y-FORWARD_PIVOT_M*sin(self._yaw),
                                 self._yaw)
            self._estimate, self._positions = state, pos
            return state
        except PassiveOdomFault as exc:
            self.fault = self.fault or str(exc)
            raise
