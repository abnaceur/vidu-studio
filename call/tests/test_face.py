"""Regression checks for one portrait, the closed motion graph and the baked gestures."""

import itertools
import json
import unittest

import av
import numpy as np
from call.direction import BASIC_FACE, FACE, HEAD
from call.voice import MEDIA, Motion

LAYOUT = json.loads((MEDIA / "motion.json").read_text())


def pixels(path):
    with av.open(str(path)) as video:
        return next(video.decode(video=0)).to_ndarray(format="gray")


class Continuity(unittest.TestCase):
    def test_one_portrait_for_every_direction(self):
        self.assertEqual(pixels(MEDIA / "preview.webp").shape, (896, 1184))
        info = LAYOUT["head"]
        w, h, cols = info["width"], info["height"], info["cols"]
        names = {f"{a}-{b}" for a, b in itertools.product(HEAD, BASIC_FACE)}
        names.remove("steady-blink")
        names.update({"rest-neutral", "attend-neutral", "listen-neutral", "breath-neutral", "blink-blink"})
        self.assertEqual(names, {c["name"] for c in LAYOUT["clips"]})
        self.assertEqual(names, {f.stem for f in (MEDIA / "face").glob("*.webp")})
        anchor = pixels(MEDIA / "face/rest-neutral.webp")[:h, :w].astype(np.int16)
        for clip in LAYOUT["clips"]:
            with self.subTest(name=clip["name"]):
                n = clip["length"]
                head = pixels(MEDIA / "face" / (clip["name"] + ".webp"))
                self.assertEqual(head.shape, (h * ((n + cols - 1) // cols), w * cols))
                self.assertLess(clip["peak"], n)
                # Compression may vary slightly depending on adjacent tiles.
                self.assertLess(np.abs(head[:h, :w] - anchor).mean(), 2)
                x, y = (n - 1) % cols * w, (n - 1) // cols * h
                self.assertLess(np.abs(head[y : y + h, x : x + w] - anchor).mean(), 5)
                transforms = np.array(clip["transforms"])
                self.assertEqual(transforms.shape, (n, 6))
                self.assertTrue(np.isfinite(transforms).all())
                self.assertTrue(np.allclose(transforms[0], LAYOUT["clips"][0]["transforms"][0]))
                grid = np.array(clip["grids"])
                self.assertEqual(grid.shape, (n, 15 * 13 * 2))
                self.assertFalse(grid[0].any())
                self.assertLessEqual(np.abs(grid).max(), 100)

    def test_bounded_mouth_motion_and_interruptions(self):
        mouth = LAYOUT["mouth"]
        poses = mouth["poses"]
        n = len(mouth["release"])
        self.assertEqual(len(mouth["midpoints"]), n)
        self.assertEqual(len(LAYOUT["intro"]), 129)
        for i, j, distance in mouth["edges"]:
            self.assertLess(distance, 29)
            self.assertLess(abs(poses[i]["gap"] - poses[j]["gap"]), 10.25)
            self.assertLess(abs(poses[i]["width"] - poses[j]["width"]), 12)
            mid = mouth["midpoints"][i][str(j)]
            self.assertEqual(mid, mouth["midpoints"][j][str(i)])
            self.assertLess(mid, n)
        for i, indices in enumerate(mouth["release"]):
            self.assertEqual(indices[0], i)
            self.assertEqual(indices[-1], 0)
            self.assertTrue(all(0 <= k < n for k in indices))
            self.assertLessEqual(len(indices), 7)
        # A wrong atlas cannot silently turn into a blank jaw.
        with av.open(str(MEDIA / "atlas.webp")) as file:
            w, h = file.streams.video[0].width, file.streams.video[0].height
            self.assertEqual(w, mouth["width"] * mouth["cols"])
            self.assertEqual(h, mouth["height"] * ((n + mouth["cols"] - 1) // mouth["cols"]))

    def test_all_speech_paths_are_renderable(self):
        actor = Motion()
        samples = ["mɪstə pɪp", "fɪfti fɔɹ", "ˈɑɪˌwɔk", "wəʊ ɑɹ jʊ", "kəmpjˈutɚ", "pabaaːpam"]
        for text, expression in itertools.product(samples, FACE):
            ends = np.cumsum([4] + [(i % 4) + 1 for i in range(len(text))] + [6])
            path = actor.sequence(text, ends, 0.025, ends[-1] / 40, expression=expression)
            self.assertEqual(path[-1], 0)
            for i, j in itertools.pairwise([0, *path]):
                self.assertTrue(np.isfinite(actor.cost[i, j]))
                if i != j:
                    self.assertIn(str(j), LAYOUT["mouth"]["midpoints"][i])
