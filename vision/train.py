#!/usr/bin/env python3
"""Audit the dataset, fine-tune YOLO, then evaluate frozen weights."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
import yaml

CLASSES = ('food', 'tool', 'instrument', 'medicine')


def audit(data, output):
    config = yaml.safe_load(data.read_text(encoding='utf-8'))
    if tuple(config['names'][i] for i in range(len(CLASSES))) != CLASSES:
        raise ValueError('Class map does not match the ROS detector')
    dataset = Path(config['path'])
    if not dataset.is_absolute():
        dataset = data.parent / dataset
    splits = ('train', 'val', 'test')
    route_splits = {}
    seen = {}
    stats = {split: Counter({name: 0 for name in CLASSES}) for split in splits}
    backgrounds = Counter()
    with (dataset / 'manifest.csv').open(newline='') as manifest:
        for frame in csv.DictReader(manifest):
            split = frame['split']
            route = frame['scene_seed'], frame['route']
            if route_splits.setdefault(route, split) != split:
                raise ValueError(f'Route {route} spans several splits')
            image = dataset / frame['image']
            if image.parent != dataset / config[split]:
                raise ValueError(f'Split directory mismatch: {image}')
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in seen:
                if seen[digest] != split:
                    raise ValueError(f'Exact duplicate crosses splits: {image}')
            seen[digest] = split
            label = dataset / 'labels' / split / image.with_suffix('.txt').name
            rows = []
            for line in label.read_text().splitlines():
                index, x, y, width, height = map(float, line.split())
                if (not index.is_integer() or not 0 <= index < len(CLASSES)
                        or not np.isfinite([x, y, width, height]).all()
                        or min(width, height) <= 0 or min(x - width/2, y - height/2) < -1e-6
                        or max(x + width/2, y + height/2) > 1.000001):
                    raise ValueError(f'Invalid box in {label}')
                class_name = CLASSES[int(index)]
                stats[split][class_name] += 1
                rows.append((class_name, x, y, width, height))
            if len(rows) != int(frame['labels']):
                raise ValueError(f'Label count mismatch: {label}')
            if not rows:
                backgrounds[split] += 1
            # Save one annotated example for each split and class.
            missing = {name for name, *_ in rows if not (output / f'{split}-{name}.jpg').exists()}
            if missing:
                canvas = cv2.imread(str(image))
                image_h, image_w = canvas.shape[:2]
                for name, x, y, width, height in rows:
                    left, top = round((x-width/2)*image_w), round((y-height/2)*image_h)
                    right, bottom = round((x+width/2)*image_w), round((y+height/2)*image_h)
                    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 255, 100), 2)
                    cv2.putText(canvas, name, (left, max(top-4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (0, 255, 100), 1)
                for name in missing:
                    cv2.imwrite(str(output / f'{split}-{name}.jpg'), canvas)
    if any(not all(stats[split].values()) for split in splits):
        raise ValueError(f'Every route split must contain all classes: {stats}')
    return {'labels': stats, 'negative_frames': backgrounds, 'routes': len(route_splits)}


def evaluate(weights, data, split, args, output):
    model = YOLO(str(weights))
    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
        raise ValueError('Weights contain an unexpected category map')
    return model.val(data=str(data), split=split, imgsz=args.imgsz, batch=args.batch,
                     device=args.device, project=str(output), name=split, plots=True)


def report(metrics):
    box = metrics.box
    classes = {}
    for row, index in enumerate(box.ap_class_index):
        p, r, map50, map95 = map(float, box.class_result(row))
        classes[CLASSES[index]] = dict(precision=p, recall=r, map50=map50, map50_95=map95)
    return {'aggregate': {name: float(value) for name, value in metrics.results_dict.items()},
            'classes': classes,
            'ms_per_image': {name: float(value) for name, value in metrics.speed.items()}}


def frozen_operating_point(weights, data, args, output, threshold):
    config = yaml.safe_load(data.read_text(encoding='utf-8'))
    root = Path(config['path'])
    if not root.is_absolute():
        root = data.parent / root
    paths = sorted((root / config['test']).glob('*.png'))
    errors = output / 'frozen-test-errors'
    errors.mkdir()
    stats = {name: Counter(expected=0, matched=0, false_positive=0, near=0, near_missed=0)
             for name in CLASSES}
    model = YOLO(str(weights))
    # Ultralytics treats a Python list as one in-memory batch. Bound GPU use
    # even when evaluating a large held-out split.
    predictions = (
        result
        for start in range(0, len(paths), args.batch)
        for result in model.predict([str(p) for p in paths[start:start + args.batch]],
                                    imgsz=args.imgsz, device=args.device,
                                    conf=threshold, verbose=False)
    )
    saved = 0
    for result in predictions:
        label = root / 'labels' / 'test' / Path(result.path).with_suffix('.txt').name
        height, width = result.orig_shape
        ground = []
        for line in label.read_text(encoding='utf-8').splitlines():
            category, x, y, w, h = map(float, line.split())
            box = np.array([x-w/2, y-h/2, x+w/2, y+h/2]) * [width, height, width, height]
            near = w >= 0.25 or y+h/2 >= 0.98
            ground.append((int(category), box, near))
            stats[CLASSES[int(category)]]['expected'] += 1
            stats[CLASSES[int(category)]]['near'] += int(near)
        used = set()
        bad = 0
        for prediction in result.boxes.data.cpu().numpy():
            box, category = prediction[:4], int(prediction[5])
            best_iou, best_index = 0.5, None
            for index, (expected, answer, _) in enumerate(ground):
                if index in used or expected != category:
                    continue
                intersection = np.prod(np.maximum(np.minimum(box[2:], answer[2:]) -
                                                    np.maximum(box[:2], answer[:2]), 0))
                union = np.prod(box[2:] - box[:2]) + np.prod(answer[2:] - answer[:2]) - intersection
                if union > 0 and intersection/union >= best_iou:
                    best_iou, best_index = intersection/union, index
            if best_index is None:
                bad += 1
                stats[CLASSES[category]]['false_positive'] += 1
            else:
                used.add(best_index)
                stats[CLASSES[category]]['matched'] += 1
        for index, (category, _, near) in enumerate(ground):
            stats[CLASSES[category]]['near_missed'] += int(near and index not in used)
        if saved < 12 and (bad or len(used) < len(ground)):
            canvas = result.plot()
            for category, box, _ in ground:
                x1, y1, x2, y2 = np.rint(box).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(canvas, 'label ' + CLASSES[category], (x1, max(y1-6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
            cv2.imwrite(str(errors / Path(result.path).name), canvas)
            saved += 1
    return {'confidence': threshold, 'match_iou': 0.5, 'classes': stats, 'saved_errors': saved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=Path.home() / '.cache' / 'training-yolo' / 'yolo26n.pt')
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('batch size must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = args.data.resolve()
    audit_dir = output / 'label-audit'
    audit_dir.mkdir()
    parameters = {name: str(value) if isinstance(value, Path) else value
                  for name, value in vars(args).items()}
    info = {'training': {**parameters, 'data': str(data), 'output': str(output)},
            'dataset': audit(data, audit_dir),
            'python': platform.python_version(), 'torch': torch.__version__,
            'ultralytics': ultralytics.__version__, 'cuda': torch.version.cuda}
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this environment')
        torch.ones(1, device=f'cuda:{args.device}').sum().item()
        info['gpu'] = torch.cuda.get_device_name(int(args.device))
    metadata = output / 'experiment.json'
    metadata.write_text(json.dumps(info, indent=2), encoding='utf-8')
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    if args.model.is_file():
        info['initial_weights_sha256'] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    model.train(data=str(data), device=args.device, epochs=3 if args.smoke else args.epochs,
                batch=args.batch, imgsz=args.imgsz, seed=args.seed, workers=2,
                project=str(output), name='fit', plots=True)
    weights = output / 'fit' / 'weights' / 'best.pt'
    validation = evaluate(weights, data, 'val', args, output)
    info['validation'] = report(validation)
    threshold = 0.35
    if hasattr(validation.box, 'px') and np.size(getattr(validation.box, 'f1_curve', [])):
        optimum = int(np.argmax(np.mean(validation.box.f1_curve, axis=0)))
        threshold = max(0.01, float(validation.box.px[optimum]))
    info['validation_operating_confidence'] = threshold
    weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    info['weights_sha256'] = weight_hash
    (output / 'best.pt.sha256').write_text(f'{weight_hash}  fit/weights/best.pt\n', encoding='utf-8')
    if not args.smoke:
        info['frozen_test'] = report(evaluate(weights, data, 'test', args, output))
        info['frozen_operating_point'] = frozen_operating_point(weights, data, args, output, threshold)
    metadata.write_text(json.dumps(info, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
