"""Decode the shipped footage and check that the labelled gestures really move."""

import json
import unittest

import av
import numpy as np
from call.voice import MEDIA, BodyMotion

BODY = MEDIA / "body"


def frames(name):
    with av.open(str(BODY / name)) as source:
        track = source.streams.video[0]
        assert (track.width, track.height, track.average_rate) == (1184, 896, 24)
        for picture in source.decode(video=0):
            yield picture.to_ndarray(format="rgb24")


def hands(frame):
    # The desk starts at y=790. Sample inside the sleeves to exclude the arms
    # and the window. Skin tone here is specific to this set and this actor.
    r, g, b = np.moveaxis(frame[452:807, 361:846].astype(np.int16), 2, 0)
    warm = (r - g > 18) & (r - b > 34) & (g > 43) & (r > 93) & (r < 249)
    result = []
    for part in (warm[:, :229], warm[:, 229:]):
        rows = np.flatnonzero(part.sum(axis=1) > 17)
        result.append(int(rows[3]) + 452 if rows.size > 4 else 807)
    return result


class BodyPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = json.loads((BODY / "motion.json").read_text())
        cls.poses = cls.layout["performance"]["actions"]

    def test_speech_gestures_have_hand_and_shoulder_motion(self):
        tracks = []
        for f in frames("body.mp4"):
            # Track the left and right upper edges of the navy polo.
            r, _, b = np.moveaxis(f[281:610].astype(np.int16), 2, 0)
            cloth = (r < 90) & (b < 118) & (b > r - 10)
            shoulder = [int((cloth[:, x : x + 12].sum(1) > 6).argmax()) for x in (389, 790)]
            tracks.append([*hands(f), *shoulder])
        self.assertEqual(len(tracks), len(self.layout["transforms"]))
        traces = np.asarray(tracks)
        gestures = [a for a in self.poses if a["role"] in ("beat", "offer", "explain")]
        self.assertGreaterEqual(len(gestures), 1)
        lifts = []
        shoulders = []
        for action in gestures:
            start = action["start"]
            segment = traces[start : start + action["frames"]]
            change = np.ptp(segment, axis=0)
            lifts.append(change[:2])
            shoulders.append(change[2:].max())
            self.assertGreater(change[:2].max(), 42, action["name"])
        self.assertGreater(np.max(lifts, axis=0)[0], 90, lifts)
        self.assertGreater(max(shoulders), 0)
        self.assertEqual(self.poses[0]["role"], "welcome")
        self.assertGreaterEqual(self.poses[0]["frames"], 129)
        self.assertTrue(any(a["role"] == "listen" for a in self.poses))

    def test_listening_keeps_both_hands_low(self):
        baseline = np.array([hands(frame) for frame in frames("listening.mp4")])
        self.assertEqual(len(baseline), len(self.layout["idleTransforms"]))
        self.assertGreater(baseline.min(), 630)

    def test_body_speech_uses_the_seated_atlas(self):
        motion = BodyMotion()
        closed = self.layout["performance"]["closed"]
        self.assertLess(closed, len(motion.poses))
        self.assertEqual(motion.cost.shape, (len(motion.poses), len(motion.poses)))
        with av.open(str(BODY / "atlas.webp")) as file:
            atlas = file.streams.video[0]
            self.assertEqual(atlas.width, self.layout["width"] * self.layout["cols"])
            capacity = atlas.height // self.layout["height"] * self.layout["cols"]
        self.assertGreaterEqual(capacity, len(motion.poses))
        speech = motion.sequence("aʊweɪ", np.arange(1, 8) * 4, 0, 0.7)
        self.assertGreater(len(set(speech)), 4)
        self.assertEqual(len(speech), 17)
        self.assertTrue(all(0 <= frame < capacity for frame in speech))
