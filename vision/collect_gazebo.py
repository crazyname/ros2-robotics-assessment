#!/usr/bin/env python3
"""Collect labelled, route-grouped Gazebo RGB frames for offline training."""
import argparse
import csv
from contextlib import ExitStack
import hashlib
from math import atan2, cos, sin
from multiprocessing import get_context
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_share_path
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.camera_info_pb2 import CameraInfo
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.boolean_pb2 import Boolean
import numpy as np
from threading import Condition
from training_sim.field import element, world_document
import yaml

CLASSES = ('food', 'tool', 'instrument', 'medicine')
TOPIC = '/dataset/camera'
POSE_SERVICE = '/world/training_room/set_pose'


def routes(config, count, seed, split):
    rng = Random(seed)
    for scene_route in range(count):
        for row, xx in enumerate(config['storage_rows']):
            for column, yy in enumerate(config['storage_columns']):
                for variant in range(2):
                    start = rng.uniform(0.97, 1.66)
                    lateral = {'train': (0.10, 0.35), 'val': (0.36, 0.44), 'test': (0.45, 0.54)}
                    side = rng.uniform(*lateral[split]) * (-1 if variant == 0 else 1)
                    yaw_bias = rng.uniform(-0.18, 0.18)
                    frames = []
                    for alpha in np.linspace(0, 1, 13):
                        distance = (1 - alpha)*start + alpha*rng.uniform(0.42, 0.48)
                        x = xx - distance
                        y = yy + side*(1 - alpha*0.94)
                        yaw = atan2(yy - y, xx - x) + yaw_bias*(1 - alpha*0.8)
                        frames.append((x, y, yaw))
                    yield f'{scene_route:02d}-{row}-{column}-{variant}', frames
        yield f'{scene_route:02d}-background', [
            (-0.45, 0.0, yaw) for yaw in np.linspace(-1.0, 1.0, 7)
        ]


def build_world(config, share, directory, seed):
    sensor_file = get_package_share_path('training_description') / 'urdf' / 'sensors.xacro'
    from xml.etree import ElementTree as xml
    sensor = xml.parse(sensor_file).find(".//sensor[@type='rgbd_camera']")
    sensor.find('topic').text = TOPIC
    scene = world_document(config, 1.0, seed, share / 'assets' / 'labels')
    world = scene.getroot().find('world')
    camera = element(world, 'model', name='dataset_camera')
    element(camera, 'static', 'true')
    element(camera, 'pose', '-0.20 0 0.53 0 0.75 0')
    element(camera, 'link', name='camera').append(sensor)
    positions = []
    near = list(config['near_order'])
    far = near.copy()
    Random(seed).shuffle(far)
    for model in world.findall('model'):
        name = model.get('name')
        if name.startswith('cargo_'):
            index = int(name.split('_')[1])
            category = (near + far)[index]
            position = [float(v) for v in model.findtext('pose').split()[:3]]
            positions.append((CLASSES.index(category), position))
            model.find('static').text = 'true'
    file = directory / 'dataset.sdf'
    scene.write(file, encoding='utf-8', xml_declaration=True)
    return file, positions


def init_pose_client():
    # Isolate blocking transport requests from the image callback threads.
    global pose_client
    pose_client = Node()


def move_camera(x, y, yaw, height=0.53, pitch=0.75):
    px = x + 0.245*cos(yaw)
    py = y + 0.245*sin(yaw)
    cp, sp, cy, sy = cos(pitch/2), sin(pitch/2), cos(yaw/2), sin(yaw/2)
    request = Pose(name='dataset_camera')
    request.position.x, request.position.y, request.position.z = px, py, height
    q = request.orientation
    q.x, q.y, q.z, q.w = -sy*sp, cy*sp, sy*cp, cy*cp
    for _ in range(4):
        ok, response = pose_client.request(POSE_SERVICE, request, Pose, Boolean, 3000)
        if ok and response.data:
            return px, py, height
    raise RuntimeError(f'Camera move failed at {px}, {py}')


class Camera:
    def __init__(self):
        self.node = Node()
        self.ready = Condition()
        self.frames = {}
        self.sequence = 0
        self.latest = None
        for name in ('camera_info', 'image', 'depth_image'):
            kind = CameraInfo if name == 'camera_info' else Image
            self.node.subscribe(kind, TOPIC + '/' + name,
                                lambda msg, key=name: self.receive(key, msg))

    def receive(self, key, msg):
        stamp = msg.header.stamp
        with self.ready:
            frame = self.frames.setdefault((stamp.sec, stamp.nsec), {})
            frame[key] = msg
            if len(frame) == 3:
                self.latest = frame
                self.sequence += 1
                self.ready.notify_all()
            while len(self.frames) > 8:
                del self.frames[next(iter(self.frames))]

    def capture(self, timeout=12):
        # Allow pose commands to reach the renderer before sampling.
        with self.ready:
            target = self.sequence + 3
            if not self.ready.wait_for(lambda: self.sequence >= target, timeout):
                raise RuntimeError(f'Missing RGB-D frames: {[list(f) for f in self.frames.values()]}')
            frame = self.latest
        rgb, depth = frame['image'], frame['depth_image']
        if rgb.step != rgb.width*3 or depth.step != depth.width*4:
            raise ValueError('Expected packed RGB8 and float depth')
        image = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
        metres = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR), metres, frame['camera_info'].intrinsics.k


def labels_from_depth(depth, k, camera, yaw, pitch, positions, edge):
    if depth.ndim != 2 or not np.isfinite(k).all() or min(k[0], k[4]) <= 0:
        raise ValueError('Invalid RGB-D calibration')
    height, width = depth.shape
    v, u = np.nonzero(np.isfinite(depth) & (depth >= 0.2) & (depth <= 5.0))
    z = depth[v, u]
    right = (u - k[2])*z/k[0]
    down = (v - k[5])*z/k[4]
    forward = cos(pitch)*z - sin(pitch)*down
    vertical = -sin(pitch)*z - cos(pitch)*down
    x = camera[0] + cos(yaw)*forward + sin(yaw)*right
    y = camera[1] + sin(yaw)*forward - cos(yaw)*right
    z = camera[2] + vertical
    rows = []
    for category, (bx, by, bz) in positions:
        radius = edge/2 + 0.012
        # Exclude the floor and painted storage square below each box.
        inside = ((np.abs(x - bx) < radius) & (np.abs(y - by) < radius)
                  & (np.abs(z - bz) < radius) & (z > bz - edge/2 + 0.005))
        if np.count_nonzero(inside) < 45:
            continue
        left, right = int(u[inside].min()), int(u[inside].max()) + 1
        top, bottom = int(v[inside].min()), int(v[inside].max()) + 1
        if min(right - left, bottom - top) >= 8:
            rows.append((category, (left + right)/(2*width), (top + bottom)/(2*height),
                         (right - left)/width, (bottom - top)/height))
    return rows


def terminate(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--routes-per-scene', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs=3, default=[7, 23, 41])
    args = parser.parse_args()
    if args.routes_per_scene < 1 or len(set(args.seeds)) != 3:
        parser.error('use at least one route set and three unique scene seeds')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    share = get_package_share_path('training_sim')
    config = yaml.safe_load((share / 'config' / 'field.yaml').read_text())
    counts = {}
    seen = set()
    split_counts = (args.routes_per_scene, max(1, round(args.routes_per_scene*0.22)),
                    max(1, round(args.routes_per_scene*0.22)))
    with (output / 'manifest.csv').open('x', newline='') as manifest:
        writer = csv.writer(manifest)
        writer.writerow(['image', 'split', 'scene_seed', 'route', 'labels', 'x', 'y', 'yaw'])
        for split, seed, count in zip(('train', 'val', 'test'), args.seeds, split_counts):
            images, labels = (output / parent / split for parent in ('images', 'labels'))
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            class_counts = [0]*len(CLASSES)
            with ExitStack() as stack:
                directory = Path(stack.enter_context(TemporaryDirectory(prefix='training-dataset-')))
                world, positions = build_world(config, share, directory, seed)
                log = stack.enter_context((output / f'gazebo-{split}.log').open('w'))
                gazebo = subprocess.Popen(
                    ['gz', 'sim', '-s', '-r', '--headless-rendering', str(world)],
                    stdout=log, stderr=subprocess.STDOUT,
                )
                stack.callback(terminate, gazebo)
                node = Camera()
                for name in ('camera_info', 'image', 'depth_image'):
                    stack.callback(node.node.unsubscribe, TOPIC + '/' + name)
                node.capture(timeout=40)
                client = stack.enter_context(get_context('spawn').Pool(1, initializer=init_pose_client))
                for route, frames in routes(config, count, seed, split):
                    manifest.flush()
                    previous = None
                    for index, (x, y, yaw) in enumerate(frames):
                        optical_origin = client.apply(move_camera, (x, y, yaw))
                        image, depth, intrinsics = node.capture()
                        thumbnail = cv2.resize(image, (80, 45)).astype(np.float32)
                        digest = hashlib.sha256(image.tobytes()).digest()
                        if digest in seen or (
                            previous is not None and np.mean(np.abs(thumbnail - previous)) < 1.2
                        ):
                            continue
                        seen.add(digest)
                        previous = thumbnail
                        rows = labels_from_depth(
                            depth, intrinsics, optical_origin, yaw, 0.75, positions, config['box_size'],
                        )
                        stem = f'gazebo-{seed}-{route}-{index:02d}'
                        path = images / (stem + '.png')
                        if not cv2.imwrite(str(path), image):
                            raise RuntimeError(f'Could not write {path}')
                        (labels / (stem + '.txt')).write_text(''.join(
                            f'{row[0]} ' + ' '.join(f'{value:.7f}' for value in row[1:]) + '\n'
                            for row in rows
                        ), encoding='utf-8')
                        writer.writerow([path.relative_to(output), split, seed, route,
                                         len(rows), x, y, yaw])
                        for row in rows:
                            class_counts[row[0]] += 1
            counts[split] = dict(zip(CLASSES, class_counts))
            if not all(class_counts):
                raise RuntimeError(f'Missing class in {split}: {counts[split]}')
    (output / 'data.yaml').write_text(yaml.safe_dump({
        'path': str(output), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
        'names': dict(enumerate(CLASSES)),
    }, sort_keys=False), encoding='utf-8')
    (output / 'counts.yaml').write_text(yaml.safe_dump(counts, sort_keys=False), encoding='utf-8')
    print(counts)


if __name__ == '__main__':
    main()
