"""Offline checks for the first-bay route comparison."""
import unittest

import numpy as np

import m1_front_rack_advisory as rack
from m1_navigation import RESERVE, swept_clearance
from m1_rack_route_search import SUPPORT_TIE, search_first_rack
from p12_plan import Grid, config


class RackSearch(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.grid = Grid(self.cfg, self.cfg['bar_gap'])
        self.start = (*self.cfg['start_center'], 0.)

    def test_first_bay(self):
        from m1_wall_visibility import WallVisibility

        result = search_first_rack(self.grid, self.cfg, self.start, WallVisibility(self.cfg))
        old, new = result.baseline, result.candidate
        self.assertEqual(old.plan, rack.propose_first_rack(self.grid, self.cfg, self.start))
        self.assertIsNotNone(new)
        self.assertTrue(old.weak_runs)
        self.assertFalse(new.weak_runs)
        self.assertGreater(new.counts.min(), old.counts.min())
        self.assertGreaterEqual(new.counts.min(), result.best_min_columns-SUPPORT_TIE)
        plan = new.plan
        self.assertEqual(plan.view, old.plan.view)
        self.assertEqual(plan.center[:2], old.plan.center[:2])
        self.assertGreater(plan.front[2][0], old.plan.front[2][0])
        self.assertLess(plan.length_m, rack.MAX_CENTER_LENGTH_M)
        self.assertGreater(swept_clearance(self.grid, plan.center), RESERVE)
        tail = swept_clearance(self.grid, plan.center[2:])-rack.REAR_SAGITTA_DEBIT_M
        self.assertGreater(tail, rack.TAIL_RESERVE_M)
        self.assertEqual(tail, plan.turn_clearance_m)

    def test_left_view_has_more_support_without_cargo_labels(self):
        from m1_wall_visibility import WallVisibility
        from m1_navigation import rack_viewpoints

        cfg = dict(self.cfg)
        del cfg['near_order']
        choice = search_first_rack(self.grid, cfg, self.start, WallVisibility(cfg), left=True)
        self.assertEqual(choice.candidate.plan.view, rack_viewpoints(cfg)[1])
        self.assertFalse(choice.candidate.weak_runs)
        self.assertGreaterEqual(choice.candidate.counts.min(), 19)
        self.assertAlmostEqual(choice.candidate.plan.front[2][0], .260)
        self.assertGreater(choice.candidate.plan.turn_clearance_m, rack.TAIL_RESERVE_M)

    def test_reject_a_new_gap_on_the_second_arc(self):
        class LateGap:
            def counts(self, poses):
                counts = np.full((len(poses), 2), 60)
                counts[(poses[:, 0] < .125) & (poses[:, 2] < -.2), 0] = 5
                counts[poses[:, 1] < -.35, 1] = 7
                return counts

        result = search_first_rack(self.grid, self.cfg, self.start, LateGap())
        self.assertGreater(result.evaluated, 0)
        self.assertEqual(result.baseline.weak_runs[-1][1], len(result.baseline.poses)-1)
        self.assertIsNone(result.candidate)


if __name__ == '__main__':
    unittest.main()
