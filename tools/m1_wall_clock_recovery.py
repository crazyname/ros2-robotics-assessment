"""Zero-only recovery for a brief clock stall after a confirmed front-rack stop.

The normal Mission guard remains authoritative. This class never grants
motion, refreshes evidence, replaces a localization fix, or counts a wheel
sample. The original recovery deadline and a 250 ms maximum total clock-gap
bound limit this non-motion wait.
"""
from time import monotonic_ns

from m1_navigation import require, stowed

MS = 1_000_000
MAX_REVOKED_CLOCK_GAP_MS = 250


def _fresh(now, stamp):
    # Exactly the original 120 ms clock/joint/controller guard.
    return stamp > 0 and 0 <= now-stamp < 120*MS


class WallClockStopRecovery:
    def __init__(self, node, *, deadline_ns):
        self.node, self.zero, self.deadline_ns = node, node.zero, deadline_ns
        self.ready = self.waiting = self.used = False
        self.until = None

    def _bound(self, now):
        n, zero = self.node, self.zero
        require(n.active and n.front_rack and n.wall_tracking and n.passive_odom
                and n.wall_interruption is not None and n.summary.get('navigation') is False
                and n.transport is None and n.docking is None and n.arm_task is None
                and n.passive_motion is None and not n.passive_veto
                and n.zero is zero and zero is not None
                and zero['limited_ns'] > zero['command_ns']
                and zero['limited_rx_ns'] > zero['command_rx_ns'],
                'wall_clock_wait_requires_confirmed_zero')
        require(0 < n.clock_rx <= now and 0 < n.valid_rx <= now
                and now-n.valid_rx < 250*MS and n.sealed is False and n.pair,
                'wall_clock_wait_invalid_pose_or_seal')
        n.trace.check()
        joint = n.feedback_at_clock('joint')
        output = n.feedback_at_clock('output')
        for stamp, rx, _ in (joint, output):
            require(0 < stamp <= n.sim and 0 < rx <= now, 'wall_clock_wait_bad_feedback')
        _, q, dq = joint[2]
        require(stowed(q, dq) and output[0] >= zero['limited_ns']
                and output[1] >= zero['limited_rx_ns']
                and sum(map(abs, output[2])) < 1e-8, 'wall_clock_wait_lost_zero_or_stow')
        if now-n.checked >= 20*MS:
            try:
                require(n.exclusive(), 'controller_or_sensor_conflict')
            finally:
                n.note_slow('endpoint_graph', now)
            n.checked = now
        return joint, output

    def check(self, now=None):
        n = self.node
        now = monotonic_ns() if now is None else now
        self.ready = False
        if not self.waiting and _fresh(now, n.clock_rx):
            if self.used:
                self._bound(now)
            n.guard(require_pair=False, now=now)
            self.ready = True
            return
        if not self.waiting:
            require(not self.used, 'wall_clock_wait_repeated')
            # A stale clock with unconfirmed limiter zero is still a hard fault.
            self._bound(now)
            self.used = self.waiting = True
            self.until = min(self.deadline_ns, n.clock_rx+MAX_REVOKED_CLOCK_GAP_MS*MS)
            n.still.clear()
            n.record('wall_clock_wait', clock_rx_ns=n.clock_rx, deadline_ns=self.until)
        require(now < self.until, 'wall_clock_wait_timeout')
        joint, output = self._bound(now)
        if (_fresh(now, n.clock_rx) and
                all(_fresh(n.sim, row[0]) and _fresh(now, row[1]) for row in (joint, output))):
            # Re-entry is not a stop proof. Reapply every original gate, and
            # count only quiet samples collected after all feedback is fresh.
            n.guard(require_pair=False, now=now)
            n.still.clear()
            n.record('wall_clock_wait_recovered', clock_rx_ns=n.clock_rx,
                     joint_stamp=joint[0], output_stamp=output[0])
            self.waiting = False
            self.ready = True
            return
        # Already withdrawn authority, measured limiter zero; keep issuing
        # zero only. The stop predicate cannot produce a proof while waiting.
        if now-n.last_write >= 50*MS:
            n.write()
