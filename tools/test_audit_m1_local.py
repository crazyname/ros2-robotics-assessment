"""Synthetic post-exit tapes. No ROS graph, Gazebo process or controller."""
from collections import defaultdict
import json
from math import cos, pi, sin
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from audit_m1_local import audit, delivery
from m1_native_pose_audit import BIN_NS, ChassisTape, MODEL, SHORT_BIN_NS, capture_bin_ns
from p12_plan import config

SEC = 10**9


class DeliveryAuditTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.summary = dict(docked=True, released_pending_audit=True)
        self.events = defaultdict(list)
        def emit(event, t, **data):
            self.events[event].append(dict(event=event, stamp=t*SEC, **data))
        emit('dock_held', 0, point=[.445, 0., .2])
        emit('arm_seal_edge', 1, sealed=True, sequence=2)
        emit('pick_lifted', 3)
        emit('carry_arrived', 144)
        emit('arm_seal_edge', 146, sealed=False, sequence=3)
        emit('place_retracted', 148, category='tool')
        emit('passive_odom_authority', 4, p11_stamp_ns=4*SEC, p11_pose=[.855, .5, 0.],
             command_rx_ns=3, p11_rx_ns=1, sim_ns=4*SEC, v=.02, w=0.)
        self.report = dict(mission_exit=0, failure=None, tape_capped=False, nonzero=1,
                           dock=dict(model='cargo_1', docked=True), raised_models=['cargo_1'],
                           cargo={'cargo_1': {}})
        ns = np.arange(0, 149*SEC, BIN_NS)
        t = ns/SEC
        x = np.interp(t, [4, 140], [.855, 4.405])
        y = np.interp(x, [.855, 1.65, 4., 4.405], [.5, 0., 0., .45])
        z = np.interp(t, [1, 2.5, 144, 146], [.1, .18, .18, .1])
        self.base = np.zeros((len(t), 9))
        self.base[:, :4] = np.column_stack((ns, ns+1, x, y))
        self.base[:, 8] = 1.
        self.box = self.base.copy()
        self.box[:, 2] += .445
        self.box[:, 4] = z

    def check_failure(self, reason):
        out = delivery(self.report, self.summary, self.events, self.cfg,
                       'cargo_1', self.base, self.box)
        self.assertFalse(out['verified'])
        self.assertEqual([reason], out['failed'])

    @patch.dict(os.environ, M1_LOCAL_MODE='deliver')
    def test_complete_sealed_trial(self):
        stamp = 4*SEC
        pose = [.855, .5, 0.]
        witness = dict(stamp=stamp, source_joint_rx_ns=1, source_graph_rx_ns=1,
                       source_clock_rx_ns=1, tf_rx_ns=1, wheel_rx_ns=1)
        events = [dict(event='wall_candidate', witness=witness, rx_ns=2, stamp=stamp,
                       pose=pose, cloud_rx_ns=1, pose_rx_ns=1),
                  dict(event='cmd', v=.02, w=0., sim_ns=stamp, rx_ns=4)]
        events.extend(row for group in self.events.values() for row in group)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'observations.jsonl').write_text('\n'.join(map(json.dumps, events)))
            (root/'summary.json').write_text(json.dumps(self.summary))
            self.assertEqual(capture_bin_ns(), SHORT_BIN_NS)
            for i in range(-1, 8):
                name = MODEL if i < 0 else f'cargo_{i}'
                tape = ChassisTape(capture_bin_ns() if i < 0 else BIN_NS, model=name)
                tape.model_id = i+2
                rows = self.base if i < 0 else self.box.copy()
                if i >= 0 and i != 1:
                    rows[:, 2:5] = [self.cfg['storage_rows'][i//4],
                                    self.cfg['storage_columns'][i%4], .1]
                tape.rows = [[int(t), int(rx), *p] for t, rx, *p in rows.tolist()]
                tape.close()
                body, fault = tape.seal(0, 150*SEC)
                self.assertIsNone(fault)
                path = root/('native-chassis-audit.json' if i < 0 else f'native-{name}-audit.json')
                path.write_text(body)
            report = audit(root)
            json.dumps(report, allow_nan=False)
            self.assertTrue(report['delivery']['verified'], report['delivery'])
            self.assertEqual(report['raised_models'], ['cargo_1'])
            self.assertAlmostEqual(report['delivery']['placement']['min_zone_margin_mm'], 50.)
            path.write_text(body.replace('"rows":[[0,', '"rows":[[1,'))
            with self.assertRaisesRegex(ValueError, 'invalid_native_tape'):
                audit(root)

    def test_bypass(self):
        lateral = np.interp(self.base[:, 2], [2.5, 3., 3.96, 4.4], [0., 1.52, 1.52, 0.])
        for rows in (self.base, self.box):
            rows[:, 3] += lateral
        self.check_failure('unconfirmed_rail_passage')

    def test_transient_drop(self):
        self.box[len(self.box)//2, 4] = .1
        self.check_failure('unconfirmed_hold')

    def test_center_inside_rotated_bottom_outside(self):
        self.box[-100:, 2] += .015
        self.box[-100:, 7:9] = [sin(pi/8), cos(pi/8)]
        self.check_failure('unconfirmed_placement')

    def test_missing_release_or_reseal(self):
        self.events['arm_seal_edge'][-1]['sequence'] += 2
        self.check_failure('missing_or_broken_seal')

    def test_short_post_retraction_recording(self):
        self.box = self.box[:-35]
        self.check_failure('unconfirmed_placement')

    def test_missing_samples(self):
        self.box = np.delete(self.box, slice(500, 504), axis=0)
        self.check_failure('cargo_coverage_gap')

    def test_interrupted_run_reports_partial_hold_only(self):
        self.events['arm_seal_edge'].pop()
        del self.events['carry_arrived'], self.events['place_retracted']
        self.report['failure'] = 'watchdog'
        out = delivery(self.report, self.summary, self.events, self.cfg, 'cargo_1',
                       self.base[:3000], self.box[:3000])
        self.assertFalse(out['verified'])
        self.assertIn('no_release_feedback', out['failed'])
        self.assertGreater(out['held']['min_rise_mm'], 60)
        self.assertFalse(out['held']['rail']['box']['passed'])
        self.assertNotIn('placement', out)

    def test_other_cargo_moved(self):
        self.report['cargo']['cargo_2'] = dict(max_xy_m=.02, max_rise_m=0.)
        self.check_failure('other_cargo_moved')

    def test_tipped_box_centered_in_zone(self):
        self.box[-100:, 5:9] = [sin(.02), 0., 0., cos(.02)]
        self.check_failure('unconfirmed_placement')


if __name__ == '__main__':
    unittest.main()
