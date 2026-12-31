"""P17 synthetic feedback with the real P16 geometry. No ROS or motion."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import yaml

from m1_manipulation import CONTACT, Station, attachment_at, release_margin
from m1_mission import Arrival, MissionTree
from p12_plan import SIM

MS = 1_000_000


class MissionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))
        del self.cfg['near_order']
        self.prepare('tool')

    def prepare(self, category):
        self.base = Mock()
        self.base.poll.return_value = None
        self.arm = Mock(category=category, stage='idle', release_ns=None)
        self.arm.ready.return_value = True
        self.stopped = Mock(return_value=True)
        self.tree = MissionTree(self.cfg, category, self.base, self.arm, Mock(),
                                stopped=self.stopped)
        y = self.cfg['storage_columns'][self.cfg['zone_order'].index(category)]
        station = Station(250*MS, (.855, y, 0.), -.004, (.445, 0., 0.))
        self.pick = Arrival(station, True, True, category)

    def carry(self):
        self.tree.tick(100*MS)
        self.base.start_pickup.assert_called_once_with(self.pick.category)
        self.base.poll.return_value = self.pick
        self.tree.tick(270*MS)
        self.arm.start_pick.assert_called_once_with(self.pick.station)
        self.arm.stage = 'lifting'
        self.tree.tick(300*MS)
        self.base.start_carry.assert_not_called()
        self.arm.stage = 'carrying'
        self.arm.attachment = attachment_at(self.pick.station, CONTACT)
        self.tree.tick(400*MS)
        self.tree.tick(420*MS)
        plan = self.base.start_carry.call_args.args[0]
        self.assertEqual(plan.category, self.pick.category)
        self.assertFalse(plan.motion_authorized)
        station = Station(600*MS, plan.goal, -.004)
        self.assertGreater(release_margin(plan.category, station, self.arm.attachment,
                                          CONTACT, CONTACT), .01)
        self.base.poll.return_value = Arrival(station, True, True, plan.category, True)

    def test_category_routing_and_release_clock(self):
        for category in self.cfg['zone_order']:
            with self.subTest(category=category):
                self.prepare(category)
                self.carry()
                self.tree.tick(610*MS)
                self.arm.start_place.assert_called_once_with(self.base.poll.return_value.station)
                self.arm.stage, self.arm.release_ns = 'retracting', 850*MS
                self.assertIsNone(self.tree.tick(880*MS))
                self.arm.stage = 'retracted'
                self.assertEqual(self.tree.tick(960*MS), 'RELEASED_PENDING_AUDIT')
                self.assertEqual(self.tree.summary()['elapsed_ns'], 750*MS)
                self.assertFalse(self.tree.summary()['mission_complete'])

    def test_stop_and_station_must_be_current(self):
        self.tree.tick(100*MS)
        self.base.poll.return_value = self.pick
        self.stopped.return_value = False
        self.assertIsNone(self.tree.tick(300*MS))
        self.stopped.return_value = True
        self.assertEqual(self.tree.tick(370*MS), 'FAILED')
        self.arm.start_pick.assert_not_called()
        self.base.stop.assert_called_once_with('stale_station')

    def test_cancel_and_failure_do_not_release(self):
        for stop, expected in ((dict(cancel=True), 'CANCELLED'),
                               (dict(cancel=True, fault='seal_lost'), 'FAILED'),
                               ({}, 'FAILED')):
            with self.subTest(stop=stop):
                self.prepare('tool')
                self.carry()
                self.base.poll.return_value = replace(self.base.poll.return_value,
                                                      crossed_gate=False)
                self.assertEqual(self.tree.tick(610*MS, **stop), expected)
                self.assertEqual(self.tree.tick(630*MS), expected)
                self.base.stop.assert_called_once()
                self.arm.cancel.assert_called_once()
                self.arm.start_place.assert_not_called()

    def test_timeout_before_handoff(self):
        self.tree.tick(100*MS)
        self.assertEqual(self.tree.tick(self.tree.deadline), 'TIMED_OUT')
        self.arm.start_pick.assert_not_called()

    def test_invalid_place_feedback(self):
        self.carry()
        self.tree.tick(610*MS)
        self.arm.stage = 'retracted'
        self.assertEqual(self.tree.tick(910*MS), 'FAILED')
        self.assertEqual(self.tree.reason, 'release_unconfirmed')


if __name__ == '__main__':
    unittest.main()
