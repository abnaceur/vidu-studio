"""Build the browser's face assets from the baked, lossless 3D performances.

Only this offline build step needs opencv-python-headless and Pillow. There
is no model download, face detection or network request at call time.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

MEDIA = Path(__file__).resolve().parents[1] / "media"
RIG = MEDIA / "rig"
HEAD = dict(width=432, height=448, cols=6, display=[290, 5, 581, 602])
MOUTH = dict(width=224, height=192, cols=28)
ORIGIN = np.array([[1, 0, 144], [0, 1, 290], [0, 0, 1]])
DISPLAY = np.array([[581 / 432, 0, 290 - 40 * 581 / 432], [0, 602 / 448, 5 - 52 * 602 / 448]])
cv.setNumThreads(2)


def images(path):
    reader = cv.VideoCapture(str(path))
    try:
        while True:
            ok, image = reader.read()
            if not ok:
                break
            yield image
    finally:
        reader.release()


def webp(path, image, quality):
    channels = cv.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv.COLOR_BGR2RGB
    rgb = Image.fromarray(cv.cvtColor(image, channels))
    rgb.save(path, format="WEBP", quality=quality, method=3)


def sheet(layout, count, channels=3):
    w, h, cols = (layout[key] for key in ("width", "height", "cols"))
    out = np.zeros((h * ((count + cols - 1) // cols), w * cols, channels), np.uint8)

    def tile(i):
        x, y = i % cols * w, i // cols * h
        return out[y : y + h, x : x + w]

    return out, tile


def blend_window():
    y, x = np.mgrid[0:448, 0:432]
    f = np.clip(np.minimum.reduce([x / 38.0, (431 - x) / 38.0, (447 - y) / 38.0, (y + 0.8) / 7.0]), 0, 1)
    return (f * f * (3.0 - 2.0 * f)).astype(np.float32)[:, :, None]


class Tracker:
    """Register the moving chin against the non-speaking reference.

    Follow the nose base, jaw and lower cheeks, excluding lips and teeth.
    A fresh solve against a common frame avoids cumulative tracking drift.
    """

    def __init__(self, image):
        self.reference = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        mask = np.zeros_like(self.reference)
        cv.ellipse(mask, (256, 359), (84, 68), 0, 0, 360, 255, -1)
        mask[333:391, 197:315] = 0
        self.points = cv.goodFeaturesToTrack(self.reference, 120, 0.0004, 3, mask=mask, blockSize=5).reshape(
            -1, 2
        )

    def solve(self, image):
        target = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        moved, ok, err = cv.calcOpticalFlowPyrLK(
            self.reference, target, self.points, None, winSize=(23, 23), maxLevel=3
        )
        keep = (ok.ravel() == 1) & (err.ravel() < 16)
        transform, inliers = cv.estimateAffinePartial2D(
            self.points[keep], moved[keep], ransacReprojThreshold=1.65
        )
        if transform is None or inliers.sum() < 20:
            raise ValueError("Unstable jaw registration")
        return np.vstack([transform, [0, 0, 1]])

    def register(self, values, frames):
        # The first sample and the implicit final sample are both the same
        # reference portrait. Reduce subpixel tracking noise in between.
        source = np.stack([*values, np.eye(3)])
        source[0] = np.eye(3)
        smooth = source[:-1].copy()
        smooth[1:] = 0.13 * source[:-2] + 0.74 * source[1:-1] + 0.13 * source[2:]
        transforms = [(DISPLAY @ matrix @ ORIGIN).T.flatten().round(5).tolist() for matrix in smooth]
        ref = self.reference[290:482, 144:368]
        fields = np.stack([face_grid(im, ref, m) for im, m in zip(frames, smooth, strict=True)])
        # Filter consecutive samples without moving the shared neutral first frame.
        fields[1:] = 0.16 * fields[:-1] + 0.68 * fields[1:] + 0.16 * np.roll(fields, -1, axis=0)[1:]
        grid = np.clip(np.rint(fields * 5), -100, 100).astype(np.int8)
        return transforms, grid.reshape(len(grid), -1).tolist()


def heads():
    folder = MEDIA / "face"
    folder.mkdir(exist_ok=True)
    takes = json.loads((RIG / "takes.json").read_text())
    raw = images(RIG / "head.mkv")
    backgrounds = images(MEDIA / "dialogue/presenter.mp4")
    for _ in range(95):
        base = next(backgrounds)
    backgrounds.close()
    alpha = blend_window()
    back = (1 - alpha) * cv.resize(base[5:607, 290:871], (432, 448), interpolation=cv.INTER_AREA)
    tracker = None
    for spec in takes:
        layers, tile = sheet(HEAD, spec["length"])
        matrices = []
        frames = []
        for i in range(spec["length"]):
            image = next(raw)
            if tracker is None:
                tracker = Tracker(image)
            layer = np.round(back + alpha * image[52:500, 40:472]).astype(np.uint8)
            tile(i)[:] = layer
            matrices.append(tracker.solve(image))
            frames.append(image)
            if i == 0 and spec["name"] == "rest-neutral":
                base[5:607, 290:871] = cv.resize(layer, (581, 602), interpolation=cv.INTER_CUBIC)
                webp(MEDIA / "preview.webp", base, 96)
        spec["transforms"], spec["grids"] = tracker.register(matrices, frames)
        webp(folder / (spec["name"] + ".webp"), layers, 92)
        print("Prepared", spec["name"], flush=True)
    if next(raw, None) is not None:
        raise ValueError("Unexpected extra head frames")
    return {"fps": 24, "head": HEAD, "clips": takes}


def face_grid(image, reference, matrix):
    """Measure cheek and chin parallax after the rigid jaw alignment.

    Follow residual skin motion, leaving the center of the mouth free to
    speak. A 16-pixel grid is sufficient to follow the curved jaw during yaw.
    Values are signed fifths of a pixel in the coordinates of the atlas.
    """
    if np.array_equal(matrix, np.eye(3)):
        return np.zeros((13, 15, 2), dtype=np.float32)
    target = cv.warpAffine(
        image, (matrix @ ORIGIN)[:2], (224, 192), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    flow = cv.calcOpticalFlowFarneback(
        cv.cvtColor(target, cv.COLOR_BGR2GRAY), reference, None, 0.5, 4, 41, 4, 7, 1.5, 0
    )
    y, x = np.mgrid[:192, :224]
    radius = np.sqrt(((x - 112) / 67.0) ** 2 + ((y - 69) / 35.0) ** 2)
    flow *= np.clip((radius - 0.49) / 0.55, 0.0, 1.0)[:, :, None]
    smooth = cv.GaussianBlur(flow, (0, 0), 4)
    return np.pad(smooth, ((0, 1), (0, 1), (0, 0)), mode="edge")[::16, ::16]


def jaw_mask():
    # The feather stays inside the cheeks and clear of the nostrils, the
    # ears and the collar. Include the moving lower edge of the chin.
    contour = np.array(
        [
            (28, 48),
            (47, 32),
            (80, 23),
            (112, 39),
            (144, 23),
            (177, 32),
            (196, 48),
            (179, 100),
            (159, 153),
            (141, 167),
            (83, 167),
            (65, 153),
            (45, 100),
        ]
    )
    matte = np.zeros((MOUTH["height"], MOUTH["width"]), np.uint8)
    cv.fillPoly(matte, [contour], 255)
    return cv.GaussianBlur(matte, (41, 41), 7)


def close_paths(desc, features):
    """Every speaking pose can be interrupted, even mid-phoneme or mid-hello.

    For frames between speech poses, join the closest closing performance,
    comparing the whole mouth. A second interruption can continue the return.
    """
    release = desc["release"]
    paths = [[i, *rest] for i, rest in enumerate(release)]
    tails = {0: [0, 0]}
    for path in paths[1:]:
        for j, index in enumerate(path[:-1]):
            tails[index] = path[j:]
    indices = np.array(list(tails))
    bank = features[indices]
    results = []
    for i, feature in enumerate(features):
        if i in tails:
            results.append(tails[i])
            continue
        closest = indices[int(np.argmin(np.mean((bank - feature) ** 2, axis=(1, 2))))]
        results.append([i, *tails[closest]])
    return results


def mouths():
    desc = json.loads((RIG / "speech.json").read_text())
    frames, tile = sheet(MOUTH, desc["count"], 4)
    alpha = jaw_mask()
    features = []
    for i, image in enumerate(images(RIG / "mouth.mkv")):
        tile(i)[:] = np.dstack([image, alpha])
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        features.append(cv.resize(gray[25:119, 43:181], (32, 20), interpolation=cv.INTER_AREA))
    if len(features) != desc["count"]:
        raise ValueError("Unexpected number of articulation frames")
    release = close_paths(desc, np.array(features, dtype=np.float32))
    webp(MEDIA / "atlas.webp", frames, 94)

    poses = desc["poses"]
    mid = [{} for _ in range(desc["count"])]
    for index, (a, b, _) in enumerate(desc["edges"], start=len(poses)):
        mid[a][b] = mid[b][a] = index
    intro = desc["intro"]
    for i, index in enumerate(desc["between"]):
        mid[intro[i]][intro[i + 1]] = index
    mouth = dict(MOUTH, poses=poses, edges=desc["edges"], midpoints=mid, release=release)
    return {"mouth": mouth, "intro": intro}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head-only", type=Path, metavar="JSON", help="Build only the head sheets and save registration."
    )
    parser.add_argument(
        "--use-head", type=Path, metavar="JSON", help="Reuse previously built head sheets and registration."
    )
    args = parser.parse_args()
    layout = json.loads(args.use_head.read_text()) if args.use_head else heads()
    if args.head_only:
        args.head_only.write_text(json.dumps(layout))
        return
    layout.update(mouths())
    (MEDIA / "motion.json").write_text(json.dumps(layout, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
