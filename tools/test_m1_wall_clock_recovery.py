"""Synthetic clock/stop ordering using the actual Mission stop/reacquire code.

No ROS graph, simulator, truth tape, or motion publishers. The AST loading
isolates these two methods so their real control flow can be exercised without
importing rclpy on a test host.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from m1_navigation import RACK_APERTURE_X, RACK_TAIL_RESERVE, RESERVE, STOW, require, stowed
from m1_wall_clock_recovery import WallClockStopRecovery, MS

BASE = 10_000_000_000
SIM = 12_700_000_000


def fresh(now, stamp, limit):
    return stamp > 0 and 0 <= now-stamp < limit*MS


class Node:
    def __init__(self):
        self.now = self.clock_rx = self.valid_rx = BASE
        self.sim = SIM
        self.checked = BASE
        self.active = self.front_rack = self.wall_tracking = self.passive_odom = self.rack_search = True
        self.wall_interruption = SIM-200*MS
        self.summary = {'navigation': False}
        self.transport = self.docking = self.arm_task = self.passive_motion = None
        self.passive_veto = self.sealed = False
        self.zero = dict(command_ns=SIM-160*MS, command_rx_ns=BASE-160*MS,
                         limited_ns=SIM-140*MS, limited_rx_ns=BASE-140*MS)
        self.still = [SIM-120*MS, SIM-60*MS, SIM]
        self.last_write = BASE-18*MS
        self.pair = (SIM-200*MS, BASE-200*MS, (-.36, 0., 0.))
        self.pending = None
        self.telemetry = dict(joint=(SIM,BASE,((0.,)*4,STOW,(0.,)*4)),
                              output=(SIM,BASE,(0.,0.)))
        self.trace = SimpleNamespace(check=lambda: None)
        self.graph_ok = True
        self.events = []
        self.writes = []
        self.guard_calls = []
        self.proofs = []
        self.grid = object()
        self.wait_sequences = []
        self.predicates = []

    def feedback_at_clock(self, label):
        return self.telemetry[label]

    def exclusive(self):
        return self.graph_ok

    def note_slow(self, *args):
        pass

    def record(self, event, **values):
        self.events.append((event, values))

    def write(self, v=0., w=0.):
        # The synthetic interface has no motion-authority channel.
        assert v == w == 0.
        self.last_write = self.now
        self.writes.append((self.now,v,w))

    def guard(self, *, require_pair=True, now=None):
        now = self.now if now is None else now
        require(fresh(now,self.clock_rx,120) and fresh(now,self.valid_rx,250)
                and self.sealed is False and self.pair, 'invalid_clock_pose_or_seal')
        if require_pair:
            require(fresh(self.sim,self.pair[0],250) and fresh(now,self.pair[1],250),
                    'expired_sensor_pair')
        else:
            require(self.zero is not None, 'cannot_skip_pair_for_motion')
        for label in ('joint','output'):
            stamp, rx, data = self.feedback_at_clock(label)
            require(fresh(self.sim,stamp,120) and fresh(now,rx,120), 'stale_'+label)
        rates,q,dq = self.telemetry['joint'][2]
        require(stowed(q,dq) and self.graph_ok, 'guard_interlock')
        self.guard_calls.append((now,require_pair))
        return self.pair[0],self.pair[2],rates

    def advance(self, ms, sim_ms=None, *, feedback=False, moving=False, pair=False):
        self.now = BASE+ms*MS
        self.valid_rx = self.now
        if sim_ms is not None:
            self.sim, self.clock_rx = SIM+sim_ms*MS, self.now
        if feedback:
            assert sim_ms is not None
            rates = (.2,)*4 if moving else (0.,)*4
            self.telemetry.update(joint=(self.sim,self.now,(rates,STOW,(0.,)*4)),
                                  output=(self.sim,self.now,(0.,0.)))
            # Match the actual joint_event stop-sample reset rule.
            if moving:
                self.still.clear()
            elif self.sim>self.zero['limited_ns']:
                if self.still and self.sim-self.still[-1]>120*MS:
                    self.still.clear()
                self.still.append(self.sim)
        if pair:
            self.pair = (self.sim,self.now,(-.36,0.,0.))

    def wait_for(self, ready, timeout, failure, *, require_pair=True, camera_monitor=None):
        for args, kwargs in self.wait_sequences.pop(0):
            self.advance(*args, **kwargs)
            if camera_monitor is None:
                self.guard(require_pair=require_pair)
            else:
                camera_monitor()
            yes = ready()
            self.predicates.append((self.now, yes))
            if yes:
                return
        raise ValueError(failure)

    def record_stop(self):
        proof = dict(self.zero,first_still_ns=self.still[0],confirmed_ns=self.still[-1],
                     confirmed_rx_ns=self.telemetry['joint'][1],samples=len(self.still))
        self.proofs.append(proof)
        return proof


def actual_methods(node):
    tree = ast.parse(Path(__file__).with_name('m1.py').read_text())
    cls = next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Mission')
    methods = [x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ('stop','reacquire')]
    assert len(methods)==2
    env = dict(WallClockStopRecovery=WallClockStopRecovery, monotonic_ns=lambda: node.now,
               monotonic=lambda: node.now*1e-9, fresh=fresh, MS=MS, require=require,
               RACK_APERTURE_X=RACK_APERTURE_X, RACK_TAIL_RESERVE=RACK_TAIL_RESERVE,
               RESERVE=RESERVE, swept_clearance=lambda grid,tail:.20)
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[])),
                 '<actual Mission stop/reacquire>','exec'),env)
    node.stop = env['stop'].__get__(node)
    node.reacquire = env['reacquire'].__get__(node)


def stop_sequence():
    # Reproduce a 140 ms clock pause. At re-entry feedback is still stale
    # once, then fresh but wheels moving; only later get 120 ms quiet proof.
    return [((121,),{}),((140,8),{}),
            ((150,20),dict(feedback=True,moving=True)),
            ((170,40),dict(feedback=True,moving=True)),
            ((190,60),dict(feedback=True)),((250,120),dict(feedback=True)),
            ((310,180),dict(feedback=True))]


class WallClockRecoveryTest(unittest.TestCase):
    def make(self):
        n=Node()
        return n,WallClockStopRecovery(n,deadline_ns=BASE+2_000*MS)

    def test_stop_and_reacquire_require_new_quiet_and_new_pair(self):
        n=Node()
        actual_methods(n)
        n.wait_sequences=[stop_sequence(),
                          [((330,200),dict(feedback=True)),
                           ((350,220),dict(feedback=True,pair=True))]]
        calls=[]
        route=SimpleNamespace(index=0,path=[(-.36,0.),(.7,0.)],command=lambda p:calls.append((n.now,p)))
        with patch('m1_wall_clock_recovery.monotonic_ns',side_effect=lambda:n.now):
            stamp=n.reacquire(route,deadline=(BASE+2_000*MS)*1e-9)
        self.assertEqual(len(n.proofs),1)
        self.assertEqual(n.proofs[0]['first_still_ns'],SIM+60*MS)
        self.assertEqual(n.proofs[0]['confirmed_ns'],SIM+180*MS)
        self.assertEqual(stamp,SIM+220*MS)
        self.assertEqual(calls,[(BASE+350*MS,n.pair[2])])
        self.assertEqual([yes for _,yes in n.predicates[:6]],[False]*6)
        self.assertTrue(n.predicates[6][1])
        self.assertFalse(n.predicates[7][1])  # Old pair cannot complete recovery.
        self.assertTrue(n.predicates[8][1])
        self.assertTrue(all(v==w==0. for _,v,w in n.writes))
        self.assertEqual([e for e,_ in n.events].count('wall_clock_wait'),1)
        self.assertEqual([e for e,_ in n.events].count('wall_clock_wait_recovered'),1)

    def test_old_pair_never_authorizes(self):
        n=Node()
        actual_methods(n)
        n.wait_sequences=[stop_sequence(),
                          [((330,200),dict(feedback=True)),
                           ((350,220),dict(feedback=True))]]
        calls=[]
        route=SimpleNamespace(index=0,path=[(-.36,0.),(.7,0.)],command=lambda p:calls.append(p))
        with patch('m1_wall_clock_recovery.monotonic_ns',side_effect=lambda:n.now):
            with self.assertRaisesRegex(ValueError,'no_fresh_pair_after_recovery_stop'):
                n.reacquire(route,deadline=(BASE+2_000*MS)*1e-9)
        self.assertFalse(calls)

    def test_sustained_clock_loss_hard_stops(self):
        n,recovery=self.make()
        n.advance(121)
        recovery.check(n.now)
        self.assertFalse(recovery.ready)
        n.advance(250)
        with self.assertRaisesRegex(ValueError,'timeout'):
            recovery.check(n.now)
        self.assertFalse(recovery.ready)

    def test_seal_validity_ownership_and_rebound_hard_stop(self):
        for mutation, message in (
            (lambda n:setattr(n,'sealed',True),'invalid_pose_or_seal'),
            (lambda n:setattr(n,'valid_rx',0),'invalid_pose_or_seal'),
            (lambda n:setattr(n,'graph_ok',False),'controller_or_sensor_conflict'),
            (lambda n:n.telemetry.update(output=(n.sim,n.now,(.01,0.))),
             'lost_zero_or_stow')):
            with self.subTest(message=message):
                n,recovery=self.make()
                n.advance(121)
                recovery.check(n.now)
                n.advance(150)
                mutation(n)
                with self.assertRaisesRegex(ValueError,message):
                    recovery.check(n.now)
                self.assertFalse(recovery.ready)

    def test_no_wait_for_motion_loaded_or_unconfirmed_zero(self):
        for mutation in (
                lambda n:setattr(n,'passive_motion',object()),
                lambda n:setattr(n,'transport',object()),
                lambda n:setattr(n,'arm_task',object()),
                lambda n:n.zero.update(limited_ns=0),
                lambda n:n.summary.update(navigation=True)):
            n,recovery=self.make()
            n.advance(121)
            mutation(n)
            with self.assertRaisesRegex(ValueError,'requires_confirmed_zero'):
                recovery.check(n.now)

    def test_fresh_clock_does_not_relax_original_joint_guard(self):
        n,recovery=self.make()
        n.advance(121,8)
        with self.assertRaisesRegex(ValueError,'stale_joint'):
            recovery.check(n.now)
        self.assertFalse(recovery.ready)

    def test_ordinary_stop_still_fails_stale_clock(self):
        n=Node()
        n.wall_interruption=None
        actual_methods(n)
        n.wait_sequences=[[((121,),{})]]
        with self.assertRaisesRegex(ValueError,'invalid_clock_pose_or_seal'):
            n.stop(renewing=True)
        self.assertFalse(n.proofs)

    def test_repeat_pause_does_not_renew_hold_budget(self):
        n,recovery=self.make()
        n.advance(121)
        recovery.check(n.now)
        n.advance(140,8,feedback=True)
        recovery.check(n.now)
        self.assertTrue(recovery.ready)
        n.advance(261)
        with self.assertRaisesRegex(ValueError,'repeated'):
            recovery.check(n.now)
        self.assertFalse(recovery.ready)


if __name__=='__main__':
    unittest.main()
