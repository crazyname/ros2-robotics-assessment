"""Negative controls for offline trial reports. Run with unittest discovery."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from report_batch import evaluate
from report_faults import report


class Trial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = self.root / '01-tool-10'
        self.case.mkdir()
        self.case.with_suffix('.json').write_text('{"exit_code": 0}')
        (self.case / 'states.txt').write_text('verifying stopped pose')
        (self.case / 'alignment.csv').write_text('rgb_time,state\n1,2\n')
        (self.case / 'pickup.txt').write_text('Seal retained at lift completion')
        (self.case / 'stopped-pose.txt').write_text(
            'name: "training_robot"\nposition { x: 1 }\n'
            'orientation { z: 0.70710678 w: 0.70710678 }\n--\n'
            'name: "cargo_1"\nposition { x: 1 y: 0.46 }')
        self.data = dict(settled_in_window=True, outcome='aligned and stopped',
                         tolerance=.01, x=.45, y=0, **{'class': 'tool'})
        self.lift(1)

    def lift(self, index):
        (self.case / 'lifted-pose.txt').write_text('\n--\n'.join(
            f'name: "cargo_{i}"\nposition {{ z: {0.18 if i == index else 0.1} }}'
            for i in range(8)))

    def read(self):
        (self.case / 'result.json').write_text(json.dumps(self.data))
        return evaluate(self.root, 1, 'tool', 10)

    def test_rotation_and_physical_miss(self):
        row = self.read()
        self.assertTrue(row['aligned'] and row['lifted'])
        self.assertEqual(row['actual_x_mm'], 15)
        self.assertFalse(row['truth_in_window'])

    def test_offset_settings(self):
        self.read()
        settings = self.case / 'settings.txt'
        settings.write_text('seed=41\nstart_y_offset=-0.03\n')
        self.assertTrue(evaluate(self.root, 1, 'tool', 10, 41, -.03)['aligned'])
        for seed, offset in [(7, -.03), (41, .03)]:
            self.assertFalse(evaluate(self.root, 1, 'tool', 10, seed, offset)['aligned'])

    def test_wrong_lift(self):
        self.lift(2)
        row = self.read()
        self.assertTrue(row['wrong_lift'])
        self.assertFalse(row['lifted'])

    def test_wrong_window_or_class(self):
        self.data['x'] = .46
        self.assertFalse(self.read()['aligned'])
        self.data.update(x=.445, tolerance=.02)
        self.assertFalse(self.read()['aligned'])
        self.data.update(tolerance=.01)
        self.data['class'] = 'food'
        self.assertFalse(self.read()['aligned'])

    def test_process_failure(self):
        self.case.with_suffix('.json').write_text('{"exit_code": 1}')
        self.assertFalse(self.read()['lifted'])

    def test_moving_wheel(self):
        path = self.root / 'trace.csv'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow('phase sim_time cmd_stamp linear angular a b c d'.split())
            writer.writerow(['second_publisher', 1, 1, 0, 0, 0, 0, 0, 0])
            writer.writerow(['before_image', 2, 2, .1, 0, 1, 1, 1, 1])
            for t in (3, 3.1, 3.5):
                writer.writerow(['image', t, t, 0, 0, 0, 0, 0, .2])
        with self.assertRaisesRegex(ValueError, 'No sustained stop'):
            list(report(path))


if __name__ == '__main__':
    unittest.main()
