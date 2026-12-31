"""Stock GPU lidar angle model shared by wall fitting and visibility forecasts."""
import math

import numpy as np

STEP = math.tau / 359
# Drop the two copies of the seam in both models.
AZIMUTH = np.arange(1, 359) * STEP - math.pi
NATIVE = np.cos(AZIMUTH), np.sin(AZIMUTH)
ELEVATION = np.linspace(-.35, .60, 16)  # sensors.xacro


def _pixel_rays():
    """Approximate effective GPU rays, distinct from the reported XYZ angles.

    A 128-pixel cube face with pixel-centre sampling reproduces the quantized
    floor ranges in the stock packets. Even the steepest ring points at a
    horizontal face (tan(.6) < cos(pi/4)). All rings share its XY direction.
    """
    def pixel(coord):
        return (np.floor(coord * 64.) + .5) / 64.

    _U, _V = NATIVE
    major = np.maximum(abs(_U), abs(_V))
    u = np.where(abs(_U) == major, np.sign(_U), pixel(_U / major))
    v = np.where(abs(_V) == major, np.sign(_V), pixel(_V / major))
    norm = np.hypot(u, v)
    slope = pixel(np.tan(ELEVATION[:, None]) / major) / norm
    return (u / norm, v / norm), slope


PIXEL, SLOPE = _pixel_rays()
