"""Package rendered 512 px performances into a browser portrait bundle.

Usage: python -m call.tools.compile_portrait FRAMES BUNDLE 'left,top,right,bottom'

FRAMES holds the h*.png head states and m*.png mouth poses from the render container. The box is
the face crop in the original 1254 px portrait, so the browser can paint the moving area over it.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from call.portraits import CLIPS, EXTRA_CLIPS
from call.tools import prepare_motion as compiler

RIG = Path(__file__).resolve().parent / "rig"
U0, V0, WIDTH, HEIGHT = 40, 28, 432, 472


def tracks_file(lp):
    tracks = json.loads((Path(lp) / "tracks.json").read_text())
    names = {track["name"] for track in tracks}
    if not CLIPS <= names <= CLIPS | EXTRA_CLIPS:
        raise SystemExit("The rig tracks do not match the portrait clips.")
    return tracks


def compile_bundle(frames, bundle, box, lp, progress=print):
    frames, bundle = Path(frames), Path(bundle)
    left, top, right, _bottom = box
    unit = (right - left) / 512
    head = dict(
        width=WIDTH, height=HEIGHT, cols=6, display=[left + unit * U0, top + unit * V0, unit * WIDTH, unit * HEIGHT]
    )
    compiler.DISPLAY = np.array([[unit, 0, left], [0, unit, top]])
    (bundle / "face").mkdir(parents=True, exist_ok=True)

    def read(name):
        image = cv.imread(str(frames / (name + ".png")))
        if image is None or image.shape != (512, 512, 3):
            raise SystemExit(f"Missing rendered frame {name}.")
        return image

    tracks = tracks_file(lp)
    reference = read("m0")
    tracker = compiler.Tracker(reference)
    clips = []
    for number, track in enumerate(tracks, 1):
        keys = track.pop("keys")
        track.pop("sourceFrames", None)
        images, matrices = [], []
        layers, tile = compiler.sheet(head, track["length"])
        for i, key in enumerate(keys[:-1]):
            image = read("h" + key)
            images.append(image)
            tile(i)[:] = image[V0 : V0 + HEIGHT, U0 : U0 + WIDTH]
            matrices.append(tracker.solve(image))
        track["transforms"], track["grids"] = tracker.register(matrices, images)
        clips.append(track)
        compiler.webp(bundle / "face" / (track["name"] + ".webp"), layers, 93)
        progress(f"head {number} {len(tracks)}")

    speech = json.loads((RIG / "speech.json").read_text())
    count = speech["intro"][0]
    sheet, tile = compiler.sheet(compiler.MOUTH, count, 4)
    matte = compiler.jaw_mask()
    textures = []
    for i in range(count):
        sample = read("m" + str(i))[290:482, 144:368]
        tile(i)[:] = np.dstack((sample, matte))
        gray = cv.cvtColor(sample, cv.COLOR_BGR2GRAY)[25:119, 43:181]
        textures.append(cv.resize(gray, (32, 20), interpolation=cv.INTER_AREA))
    release = compiler.close_paths(speech, np.array(textures, dtype=np.float32))
    compiler.webp(bundle / "atlas.webp", sheet, 94)
    midpoints = [{} for _ in range(count)]
    for index, (a, b, _) in enumerate(speech["edges"], start=len(speech["poses"])):
        midpoints[a][b] = midpoints[b][a] = index
    layout = dict(fps=24, head=head, clips=clips, mouth=dict(compiler.MOUTH, midpoints=midpoints, release=release))
    (bundle / "motion.json").write_text(json.dumps(layout, separators=(",", ":")) + "\n")
    progress(f"packaged {len(clips)} clips and {len(release)} articulation samples")


def expected_frames(lp):
    """Every PNG the render container writes: mouth poses plus head states."""
    speech = json.loads((RIG / "speech.json").read_text())
    states = json.loads((Path(lp) / "states.json").read_text())
    return speech["intro"][0] + len(states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames")
    parser.add_argument("bundle")
    parser.add_argument("box")
    parser.add_argument("--lp", required=True)
    args = parser.parse_args()
    compile_bundle(args.frames, args.bundle, [int(v) for v in args.box.split(",")], args.lp)
