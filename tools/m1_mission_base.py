"""P17 base adapter for the serialized P13 writer and the P14/P16 trackers.

The supervisor supplies all I/O. No publisher, simulated pose or timer lives
here. Poll at the supervisor cadence, including between localization updates.
"""
from dataclasses import dataclass
from math import dist, isfinite
from time import monotonic_ns

from m1_carry import CarryTracker
from m1_manipulation import Station
from m1_mission import Arrival
from m1_navigation import MAX_SPEED, MAX_TURN, require, wrap

WINDOW = 120_000_000
ZERO = (0., 0.)


@dataclass(frozen=True)
class Fix:
    """Original map-frame pose, sim stamp and earliest steady receipt.

    stopped requires measured limiter zero, withdrawal of motion authority
    and three quiet wheel samples spanning at least 120 ms after that zero.
    """
    stamp_ns: int
    receipt_ns: int
    pose: tuple
    stopped: bool


class MissionBase:
    """Single-use Base implementation. All callbacks must be nonblocking.

    now() returns simulation ns. read() supplies the latest Fix. pickup(label)
    returns a tracker with the same update(pose, stamp_ns, *, stopped) and
    advice fields as CarryTracker. station(label, loaded, fix) supplies a
    same-frame Station, or None until fresh post-stop evidence is available.

    permit(label, loaded, fix, v, w) must check actual source exclusivity,
    localization, clear swept route, live obstacles and payload interlocks on
    every poll. Only literal True is a positive decision. write(v, w) is the
    sole guarded writer. It must revoke permission on zero, and recheck all
    live conditions at publication. Neither tracker can grant permission.
    """

    def __init__(self, *, now, read, pickup, station, permit, write, record):
        self.now, self.read, self.pickup = now, read, pickup
        self.station, self.permit, self.write, self.record = station, permit, write, record
        self.category = self.fault = self.tracker = None
        self.loaded = self.crossed = False
        self.last = self.arrived = self.handoff = None
        self.command = ZERO
        self.zero_since = None

    def stop(self, reason):
        """Terminal veto. A failed write may be retried, never a failed route."""
        if self.fault is not None and self.zero_since is not None:
            return
        self.fault = str(reason)
        self.tracker = None
        self.zero_since = None
        self.write(*ZERO)
        self.command = ZERO
        self.zero_since = self.now()
        self.record('mission_base_stop', reason=self.fault, loaded=self.loaded)

    def _begin(self, tracker):
        self.tracker, self.last, self.arrived, self.handoff = tracker, None, None, None
        self.write(*ZERO)
        self.command = ZERO
        self.zero_since = self.now()
        self.record('mission_base_begin', category=self.category, loaded=self.loaded)

    def start_pickup(self, category):
        require(self.category is None and self.fault is None, 'pickup_already_started')
        self.category = category
        self._begin(self.pickup(category))

    def start_carry(self, plan):
        require(self.fault is None and self.handoff is not None and not self.loaded
                and plan.category == self.category and plan.poses[0] == self.handoff.base_xyyaw,
                'unbound_carry_plan')
        self.loaded = True
        self._begin(CarryTracker(plan))

    def _fresh(self, fix):
        require(isinstance(fix, Fix) and type(fix.stopped) is bool
                and type(fix.stamp_ns) is int and type(fix.receipt_ns) is int
                and min(fix.stamp_ns, fix.receipt_ns) > 0
                and isinstance(fix.pose, tuple) and len(fix.pose) == 3
                and all(map(isfinite, fix.pose)), 'missing_or_invalid_mission_fix')
        require(0 <= self.now()-fix.stamp_ns < WINDOW
                and 0 <= monotonic_ns()-fix.receipt_ns < WINDOW, 'mission_fix_expired')

    def _check(self, fix, command):
        require(self.permit(self.category, self.loaded, fix, *command) is True,
                'mission_interlock_veto')
        # Graph queries and obstacle checks also consume the original deadline.
        self._fresh(fix)
        require(self.fault is None, 'mission_base_withdrawn')

    def _observe_station(self, fix):
        require(fix.stopped and self.command == ZERO and self.zero_since is not None
                and dist(fix.pose[:2], self.arrived.pose[:2]) <= .005
                and abs(wrap(fix.pose[2]-self.arrived.pose[2])) <= .005, 'mission_stop_drift')
        station = self.station(self.category, self.loaded, fix)
        if station is None:
            return None
        require(isinstance(station, Station) and station.stamp_ns == fix.stamp_ns
                and station.base_xyyaw == fix.pose, 'unbound_station_observation')
        self._check(fix, ZERO)
        self.handoff = station
        return Arrival(station, True, True, self.category, self.crossed)

    def poll(self):
        require(self.tracker is not None and self.fault is None, 'mission_base_inactive')
        try:
            return self._poll()
        except Exception as exc:
            self.stop(str(exc))
            raise

    def _poll(self):
        fix = self.read()
        self._fresh(fix)
        old = self.last
        if self.command != ZERO:
            # A newly delivered packet cannot revive an expired moving lease.
            self._fresh(old)
        if old is not None and old.stamp_ns == fix.stamp_ns:
            require(fix.pose == old.pose and fix.receipt_ns == old.receipt_ns,
                    'mission_fix_rewritten')
            self._check(fix, self.command)
            return self._observe_station(fix) if self.arrived else None
        if old is not None:
            require(0 < fix.stamp_ns-old.stamp_ns < WINDOW
                    and 0 < fix.receipt_ns-old.receipt_ns < WINDOW, 'mission_fix_gap')
        if self.arrived:
            self.last = fix
            self._check(fix, ZERO)
            return self._observe_station(fix)
        stopped = (self.zero_since is not None and fix.stopped
                   and fix.stamp_ns-self.zero_since >= WINDOW)
        if old is None and not stopped:
            # Each acquisition, including after lifting, needs a fresh stop.
            return None
        advice = self.tracker.update(fix.pose, fix.stamp_ns, stopped=stopped)
        self.last = fix
        v, w = advice.v, advice.w
        linear_cap, sweep_cap = MAX_SPEED, MAX_SPEED
        if self.loaded and self.tracker.plan.speed_profile in ('p1', 'p2', 'p3'):
            linear_cap, sweep_cap = self.tracker.command_limits(fix.pose[0])
        require(type(advice.request_stop) is bool and type(advice.arrived) is bool
                and 0 <= v <= linear_cap and abs(w) <= MAX_TURN
                and (not self.loaded or v+self.tracker.plan.turn_radius*abs(w) <= sweep_cap+1e-12),
                'mission_velocity_limit')
        require(not advice.arrived or advice.request_stop, 'mission_arrival_without_stop')
        if advice.request_stop or (v, w) == ZERO:
            require((v, w) == ZERO, 'mission_conflicting_stop')
            if self.zero_since is None:
                self.write(*ZERO)
                self.command = ZERO
                self.zero_since = self.now()
            self._check(fix, ZERO)
            if advice.arrived and stopped:
                self.arrived = fix
                self.crossed = self.loaded and advice.crossed is True
                require(not self.loaded or self.crossed, 'mission_missing_gate')
                self.record('mission_base_arrived', category=self.category, loaded=self.loaded,
                            stamp_ns=fix.stamp_ns, pose=fix.pose, crossed=self.crossed)
                return self._observe_station(fix)
            return None

        dt = min(.1, (fix.stamp_ns-old.stamp_ns)*1e-9) if old else .1
        require(self.zero_since is None or stopped, 'mission_restart_before_stop')
        require(abs(v-self.command[0]) <= .24*dt+1e-12 and
                abs(w-self.command[1]) <= 1.6*dt+1e-12, 'mission_velocity_slew')
        self._check(fix, (v, w))
        self.zero_since = None
        self.write(v, w)
        self.command = (v, w)
        return None
