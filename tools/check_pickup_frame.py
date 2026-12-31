#!/usr/bin/env python3
"""Replay the stowed-arm pickup frame against the measured camera transform."""
import argparse
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/training_vision/scripts'))
from cargo_geometry import box_center  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--confidence', type=float, default=0.35)
    args = parser.parse_args()
    data = ROOT / 'docs/evidence/p4'
    camera = SimpleNamespace(**json.loads((data / 'camera.json').read_text()))
    tf = (data / 'tf.txt').read_text()

    def vector(label, keys):
        values = re.search(re.escape(label) + r':? \[([^\]]+)\]', tf).group(1)
        return SimpleNamespace(**dict(zip(keys, map(float, values.split(',')), strict=True)))

    transform = SimpleNamespace(translation=vector('Translation', 'xyz'),
                                rotation=vector('Quaternion (xyzw)', 'xyzw'))
    with np.load(data / 'depth.npz') as sample:
        assert sample['encoding'] == '32FC1'
        depth = sample['depth']
    # Manually measured region for a geometry-only regression without YOLO.
    box = [180, 218, 460, 360]
    if args.weights:
        from ultralytics import YOLO
        model = YOLO(str(args.weights))
        result = model.predict(cv2.imread(str(data / 'rgb.png')), conf=args.confidence,
                               device='cpu', verbose=False)[0]
        tools = [row[:4] for row in result.boxes.data.cpu().numpy()
                 if model.names[int(row[5])] == 'tool']
        if not tools:
            raise RuntimeError('No tool detected in the pickup frame')
        box = max(tools, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
    point = box_center(depth, box, camera, transform)
    print('Estimated top centre in base_footprint (m)', point)
    assert point is not None and np.all(np.abs(point - [0.445, 0, 0.2]) < 0.02)
    for invalid in (0.0, np.nan, np.inf):
        assert box_center(np.full_like(depth, invalid), box, camera, transform) is None


if __name__ == '__main__':
    main()
