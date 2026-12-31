"""Trigger the stock renderer before controller activation. No ROS or image output."""
from threading import Event

from gz.msgs10.image_pb2 import Image
from gz.transport13 import Node


def warm():
    transport = Node()
    rgb, depth = Event(), Event()

    def discard_rgb(_):
        rgb.set()

    def discard_depth(_):
        depth.set()

    for topic, callback in (('image', discard_rgb), ('depth_image', discard_depth)):
        if not transport.subscribe(Image, '/training/camera/' + topic, callback):
            raise RuntimeError('unavailable_camera_renderer')
    if not (rgb.wait(55) and depth.wait(2)):
        raise RuntimeError('camera_renderer_timeout')
    from pathlib import Path
    Path('/capture/m1/renderer.ready').touch(exist_ok=False)
    # Keep the GPU resources alive. No data is retained or republished.
    Event().wait()


if __name__ == '__main__':
    warm()
