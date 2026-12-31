"""P17 single-item behavior tree for one isolated stock robot.

All ticks and hardware callbacks are serialized. The base owns speed commands
and monitors localization, live obstacles, stopping distance and its route.
The arm owns the action and seal.
The tree never converts an offline plan into motion authority.
"""
from dataclasses import dataclass
from math import dist, isfinite, remainder, tau
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from m1_carry import plan_carry
from m1_manipulation import observed_pick_slot

if TYPE_CHECKING:
    from m1_carry import CarryPlan
    from m1_manipulation import Station


@dataclass(frozen=True)
class Arrival:
    """Return a fresh post-stop observation until the handoff is consumed."""
    station: 'Station'
    stopped: bool
    authority_released: bool
    category: str
    crossed_gate: bool = False


class Base(Protocol):
    """Nonblocking P13/P14 adapter. Raise on a rejected request or live veto."""

    def start_pickup(self, category: str) -> None:
        """Navigate, identify the front item and align for the requested pick."""

    def start_carry(self, plan: 'CarryPlan') -> None:
        """Independently guard the proposed path before granting any motion."""

    def poll(self) -> Arrival | None:
        """Advance the active request. Return None until a fresh station is ready."""

    def stop(self, reason: str) -> None:
        """Immediately withdraw nonzero authority and request zero speed."""


class Sequence:
    """Memory sequence: tick only the running child. An exception fails the tree."""

    def __init__(self, *children):
        self.children = children
        self.index = 0

    def tick(self):
        if self.children[self.index]():
            self.index += 1
        return self.index == len(self.children)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


class MissionTree:
    """One attempt, no retry. Terminal release still needs independent zone audit."""

    def __init__(self, cfg, category, base: Base, arm, record, *, stopped, placed=()):
        _require(category in cfg['zone_order'] and category == arm.category,
                 'invalid_mission_category')
        self.cfg, self.category, self.placed = cfg, category, tuple(placed)
        _require(category not in self.placed and set(self.placed) <= set(cfg['zone_order'])
                 and len(set(self.placed)) == len(self.placed), 'invalid_placed_items')
        self.base, self.arm, self.record, self.stopped = base, arm, record, stopped
        self.run_id = uuid4().hex
        self.phase = 'WAITING'
        self.outcome = self.reason = self.release_ns = None
        self.started_ns = self.now = self.entered_ns = self.deadline = 0
        self.station = self.plan = None
        self.tree = Sequence(self._approach, self._pickup, self._plan, self._carry, self._place)

    def summary(self):
        return dict(run_id=self.run_id, category=self.category, phase=self.phase,
                    arm_stage=self.arm.stage, outcome=self.outcome, reason=self.reason,
                    started_ns=self.started_ns, release_ns=self.release_ns,
                    elapsed_ns=self.release_ns-self.started_ns if self.release_ns else None,
                    mission_complete=False)

    def _enter(self, phase, seconds):
        self.phase = phase
        self.entered_ns, self.deadline = self.now, self.now + seconds * 10**9
        self.record('mission_phase', run_id=self.run_id, category=self.category,
                    phase=phase, entered_ns=self.now)

    def _finish(self, outcome, reason):
        self.outcome, self.reason = outcome, reason
        if outcome != 'RELEASED_PENDING_AUDIT':
            # Even a failed withdrawal must not suppress the other cancellation.
            for fn in (self.base.stop, self.arm.cancel):
                try:
                    fn(reason)
                except Exception as exc:
                    self.reason += f':cancel_unconfirmed:{exc}'
        self.record('mission_result', **self.summary())
        return self.outcome

    def tick(self, sim_ns, *, cancel=False, fault=None):
        if self.outcome is not None:
            return self.outcome
        try:
            _require(type(sim_ns) is int and sim_ns > 0 and sim_ns >= self.now,
                     'invalid_mission_clock')
            self.now = sim_ns
            if fault is not None:
                raise ValueError(fault)
            if self.arm.stage == 'fault':
                raise ValueError(self.arm.fault_reason or 'arm_fault')
            if cancel:
                return self._finish('CANCELLED', 'cancel_requested')
            if not self.started_ns:
                self.started_ns = sim_ns
                self._enter('APPROACH', 300)
                self.base.start_pickup(self.category)
            if self.now >= self.deadline:
                return self._finish('TIMED_OUT', self.phase.lower() + '_timeout')
            if self.phase in ('PICKUP', 'PLAN', 'PLACE'):
                _require(self.stopped(self.now, self.station.stamp_ns), 'base_stop_lost')
            self.arm.tick()
            if self.arm.stage == 'fault':
                raise ValueError(self.arm.fault_reason or 'arm_fault')
            if self.tree.tick():
                return self._finish('RELEASED_PENDING_AUDIT', None)
        except Exception as exc:
            if self.outcome is not None:
                raise
            return self._finish('FAILED', str(exc) or type(exc).__name__)
        return None

    def _arrival(self, loaded):
        result = self.base.poll()
        if result is None:
            return False
        _require(isinstance(result, Arrival) and result.category == self.category
                 and result.authority_released is True and result.stopped is True,
                 'unconfirmed_handoff')
        station = result.station
        _require(self.entered_ns < station.stamp_ns <= self.now
                 and self.now - station.stamp_ns < 120_000_000, 'stale_station')
        if loaded:
            _require(result.crossed_gate is True, 'central_gate_unconfirmed')
            goal, pose = self.plan.goal, station.base_xyyaw
            _require(dist(goal[:2], pose[:2]) <= .010
                     and abs(remainder(goal[2]-pose[2], tau)) <= .025, 'outside_place_pose')
        else:
            _require(station.box_xyyaw is not None, 'missing_pick_observation')
            # Category is established by P14. Geometry checks only the front row.
            observed_pick_slot(station)
        if not self.stopped(self.now, station.stamp_ns) or not self.arm.ready():
            return False
        self.station = station
        return True

    def _approach(self):
        if not self._arrival(False):
            return False
        self._enter('PICKUP', 45)
        self.arm.start_pick(self.station)
        return True

    def _pickup(self):
        if self.arm.stage != 'carrying':
            return False
        _require(self.arm.attachment is not None and len(self.arm.attachment) == 4
                 and all(map(isfinite, self.arm.attachment)), 'missing_attachment')
        self._enter('PLAN', 10)
        self.plan = plan_carry(self.cfg, self.category, self.station.base_xyyaw,
                               tuple(self.arm.attachment), placed=self.placed)
        return True

    def _plan(self):
        _require(self.arm.stage == 'carrying', 'lost_load_during_planning')
        # A separate tick rechecks the seal and the stop after path planning.
        _require(self.plan.category == self.category, 'wrong_loaded_route')
        self._enter('CARRY', 600)
        self.base.start_carry(self.plan)
        return True

    def _carry(self):
        _require(self.arm.stage == 'carrying', 'lost_load_during_transport')
        if not self._arrival(True):
            return False
        self._enter('PLACE', 45)
        self.arm.start_place(self.station)
        return True

    def _place(self):
        # The timer ends at the physical release feedback, before arm retraction.
        if self.arm.release_ns is not None:
            stamp = self.arm.release_ns
            _require(self.entered_ns < stamp <= self.now and self.release_ns in (None, stamp),
                     'invalid_release_feedback')
            if self.release_ns is None:
                self.release_ns = stamp
                self.record('mission_release', run_id=self.run_id, category=self.category,
                            release_ns=stamp, elapsed_ns=stamp-self.started_ns)
        if self.arm.stage != 'retracted':
            return False
        _require(self.release_ns is not None, 'release_unconfirmed')
        return True
