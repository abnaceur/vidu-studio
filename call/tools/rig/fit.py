"""Find the square face crop that matches the proven Flash framing. Runs on the CPU in the render container.

LivePortrait's motion extractor reports the face scale and offset inside a crop. The rig, the mouth
sample window and the browser layout were calibrated for Flash, so every new portrait is cropped to
put its face at the same scale and position. Prints one JSON line: {"box": [...], "scale", "t", "angles"}.
"""

import json
import sys

import portrait
from PIL import Image

TARGET_SCALE = 1.268
TARGET_T = (-0.0247, 0.1048)
START = (186, -58, 872)  # Flash: left, top, size in the 1254 px portrait

image = Image.open("/profile.jpeg").convert("RGB")
motion = portrait.model(portrait.MotionExtractor, "motion_extractor")


def measure(left, top, size):
    portrait.inputs = lambda key, _size: image.crop((left, top, left + size, top + size))
    q = motion(portrait.inp("person", 0))
    t = q["t"].flatten()
    return float(q["scale"].flatten()[0]), (float(t[0]), float(t[1])), q


def main():
    if image.size != (1254, 1254):
        raise SystemExit("The portrait must be 1254 x 1254 pixels.")
    left, top, size = START
    for _ in range(8):
        scale, t, _q = measure(left, top, size)
        # A larger crop makes the face smaller: scale falls roughly with size ** -1.66.
        # Keep the centre while resizing.
        new = max(640, min(1100, round(size * (scale / TARGET_SCALE) ** 0.6)))
        left += (size - new) // 2
        top += (size - new) // 2
        size = new
        # Offsets are in the crop's normalized units: one unit is about half the crop.
        scale, t, _q = measure(left, top, size)
        dx, dy = t[0] - TARGET_T[0], t[1] - TARGET_T[1]
        left += round(dx * size / 2)
        top += round(dy * size / 2)
        if abs(scale - TARGET_SCALE) < 0.02 and abs(dx) < 0.006 and abs(dy) < 0.006:
            break
    scale, t, q = measure(left, top, size)
    angles = [portrait.angle(q[name]) for name in ("pitch", "yaw", "roll")]
    print(json.dumps(dict(box=[left, top, left + size, top + size], scale=scale, t=t, angles=angles)))


main()
