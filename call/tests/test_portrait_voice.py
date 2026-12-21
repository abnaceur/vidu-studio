"""Private voice conversion checks that need no recordings or model weights."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from call.portrait_voice import RATE, Converter, Reference
from call.voice import Voice


def example(speaker):
    return Reference(
        str(speaker),
        np.full((1, 120), speaker, dtype=np.int64),
        np.ones((1, 240, 80), dtype=np.float32),
        np.full((1, 192), speaker, dtype=np.float32),
    )


class VoiceConversion(unittest.TestCase):
    def test_per_request_conditioning_preserves_length_through_chunk_boundaries(self):
        inputs = []

        def encode(_, feed):
            samples = feed["audio_values"][0]
            self.assertLessEqual(len(samples), 10 * RATE)
            inputs.append(samples)
            return [np.array([[1234, 2345]], dtype=np.int64)]

        def decode(_, feed):
            speaker = int(feed["speaker_embeddings"][0, 0])
            tokens = feed["speech_tokens"][0]
            self.assertEqual(tokens[-2:].tolist(), [1234, 2345])
            self.assertTrue(np.all(tokens[:-2] == speaker))
            self.assertEqual(feed["speaker_features"].shape[1], 2 * (len(tokens) - 2))
            return [inputs[-1][None] * speaker]

        with patch("call.portrait_voice.model_session", side_effect=[Mock(), Mock()]):
            converter = Converter(False)
        converter.encoder.run.side_effect = encode
        converter.decoder.run.side_effect = decode
        signal = np.linspace(-0.2, 0.2, 18 * RATE + 23, dtype=np.float32)
        for speaker in (1, 2, 1):
            result = converter.apply(signal, example(speaker))
            self.assertEqual(result.shape, signal.shape)
            np.testing.assert_allclose(result, signal * speaker, atol=1e-6)
        self.assertEqual(len(inputs), 9)

    def test_gpu_failure_retries_on_cpu_with_same_reference(self):
        voice = example(7)
        signal = np.full(RATE, 0.1, np.float32)
        with patch.object(Converter, "_load") as load:
            converter = Converter(True)
            converter.gpu = True
            with (
                patch.object(converter, "_render", side_effect=[RuntimeError(), signal]) as render,
                self.assertLogs(level="WARNING"),
            ):
                self.assertIs(converter.apply(signal, voice), signal)
            load.assert_called_with(False)
            self.assertEqual(render.call_count, 2)
            for invocation in render.call_args_list:
                self.assertIs(invocation.args[1], voice)

    def test_a_sami_view_cannot_request_the_private_speaker(self):
        for view in ("body", "face"):
            with self.assertRaises(ValueError):
                Voice.__new__(Voice).say("Hello.", avatar=view, reference=example(2))
