"""Expressive intonation keeps the timing and changes only the melody and emphasis."""

import unittest

import numpy as np
from call import prosody
from call.direction import FACE

RATE = prosody.RATE


def voice(seconds=1.6, f0=118.0, gap=(0.7, 0.8)):
    """A buzzy, voiced test signal with a gentle pitch drift and a short silent gap."""
    t = np.arange(int(seconds * RATE)) / RATE
    pitch = f0 * (1 + 0.04 * np.sin(2 * np.pi * 1.3 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    signal = sum(np.sin(k * phase) / k for k in range(1, 14))
    envelope = np.clip(np.minimum(t, seconds - t) / 0.05, 0, 1)
    envelope[(t > gap[0]) & (t < gap[1])] = 0
    return (0.25 * signal * envelope).astype(np.float32)


def median_pitch(signal, start=0.0, stop=None):
    f0 = prosody.track(signal.astype(np.float64))
    times = np.arange(len(f0)) * prosody.HOP / RATE
    stop = times[-1] if stop is None else stop
    chosen = f0[(times >= start) & (times <= stop) & (f0 > 0)]
    return float(np.median(chosen))


class Prosody(unittest.TestCase):
    def test_tracking_finds_the_pitch_and_the_silence(self):
        f0 = prosody.track(voice().astype(np.float64))
        times = np.arange(len(f0)) * prosody.HOP / RATE
        self.assertAlmostEqual(np.median(f0[f0 > 0]), 118, delta=4)
        self.assertTrue(np.all(f0[(times > 0.72) & (times < 0.78)] == 0))

    def test_unchanged_regions_are_reconstructed_exactly(self):
        signal = voice()
        saved = prosody.STYLE["neutral"]
        prosody.STYLE["neutral"] = (0.0, 1.0, 0.0, 0.0, 0.0)
        try:
            same = prosody.apply(signal, "neutral", text="A statement")
        finally:
            prosody.STYLE["neutral"] = saved
        error = np.sum((same - signal) ** 2) / np.sum(signal**2)
        self.assertLess(error, 1e-6)

    def test_every_expression_keeps_the_length_and_level(self):
        signal = voice()
        for style in FACE:
            with self.subTest(style=style):
                out = prosody.apply(signal, style, text="Here is the result.", accent=(0.2, 0.35, 0.5))
                self.assertEqual(len(out), len(signal))
                self.assertTrue(np.isfinite(out).all())
                self.assertLessEqual(np.max(np.abs(out)), 0.98 + 1e-6)

    def test_brighter_and_calmer_tones_move_the_pitch(self):
        signal = voice()
        base = median_pitch(signal)
        happy = median_pitch(prosody.apply(signal, "happy", text="Great news."))
        serious = median_pitch(prosody.apply(signal, "serious", text="Be careful."))
        self.assertGreater(12 * np.log2(happy / base), 0.8)
        self.assertLess(12 * np.log2(serious / base), -0.3)

    def test_focus_word_and_yes_no_question_rise(self):
        signal = voice()
        emphasized = prosody.apply(signal, "neutral", text="It works.", accent=(0.25, 0.35, 0.45))
        self.assertGreater(median_pitch(emphasized, 0.3, 0.4) / median_pitch(signal, 0.3, 0.4), 2 ** (1 / 12))
        rising = prosody.apply(signal, "neutral", text="Is it working?")
        end = len(signal) / RATE
        gain = median_pitch(rising, end - 0.12, end) / median_pitch(signal, end - 0.12, end)
        self.assertGreater(12 * np.log2(gain), 2)

    def test_question_types(self):
        self.assertEqual(prosody.ending("Is the network healthy?"), "rise")
        self.assertEqual(prosody.ending("That works. Should we continue?"), "rise")
        self.assertEqual(prosody.ending("It is ready, right?"), "rise")
        self.assertEqual(prosody.ending("What would you like to know?"), "question")
        self.assertEqual(prosody.ending("It is ready."), "fall")

    def test_short_or_invalid_audio_is_returned_unchanged(self):
        short = voice(0.1)
        self.assertIs(prosody.apply(short, "happy"), short)
        bad = voice()
        bad[5] = np.nan
        self.assertIs(prosody.apply(bad, "happy"), bad)


if __name__ == "__main__":
    unittest.main()
