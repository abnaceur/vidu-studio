"""Checks for the private English voice path. All inputs here are synthetic."""

import math
import tempfile
import threading
import unittest
import wave
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from call import prosody, portrait_alignment as alignment
from call import portrait_tts as tts
from call.portrait_voice import ConversionWorker, Reference
from call.tools.prepare_portrait_voice import prepare
from call.voice import FPS, RATE, Motion, Voice


def reference():
    return tts.DirectReference(
        "private",
        np.arange(90, dtype=np.int64)[None],
        np.linspace(-1.6, 0.5, 60000, dtype=np.float32).reshape(1, 600, 100),
    )


def tone():
    return np.sin(np.arange(RATE, dtype=np.float32) * (2 * np.pi * 120 / RATE)) * 0.15


class DirectBundle(unittest.TestCase):
    def test_local_enrollment_writes_only_a_private_profile_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, text = root / "sample.wav", root / "words.txt"
            with wave.open(str(source), "wb") as recording:
                recording.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                recording.writeframes((np.tile(tone(), 3) * 32767).astype("<i2").tobytes())
            text.write_text("Here is a short test of a private speaker.", encoding="utf-8")
            with (
                patch("call.tools.prepare_portrait_voice.vocabulary", return_value={"a": 1, " ": 2}),
                patch("call.tools.prepare_portrait_voice.Tokenizer") as tokenizer,
            ):
                tokenizer.return_value.phonemize.return_value = "aaa aaa aaa aaa"
                target = root / "private"
                prepare(source, text, target)
                path = target / "voice.npz"
                self.assertEqual(list(target.iterdir()), [path])
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                current = Reference.read(target)
                self.assertIsInstance(current, tts.DirectReference)
                self.assertEqual(current.tokens[0, -1], 2)
                with self.assertRaises(FileExistsError):
                    prepare(source, text, target)
                self.assertEqual(current.signature, Reference.read(target).signature)

    def test_load_only_recognized_finite_arrays(self):
        ref = reference()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "voice.npz"
            data = dict(lux_tokens=ref.tokens, lux_features=ref.features)
            np.savez(path, **data)
            restored = Reference.read(root)
            self.assertIsInstance(restored, tts.DirectReference)
            np.testing.assert_array_equal(restored.tokens, ref.tokens)
            np.testing.assert_array_equal(restored.features, ref.features)
            for invalid in (
                dict(lux_tokens=ref.tokens - 1),
                dict(lux_tokens=ref.tokens + 360),
                dict(lux_tokens=ref.tokens[:, :3]),
                dict(lux_features=ref.features.astype(np.float16)),
                dict(lux_features=ref.features * np.nan),
                dict(lux_features=ref.features[:, :, :-1]),
                dict(lux_features=np.zeros_like(ref.features)),
                dict(lux_features=np.zeros((1, 5000, 100), np.float32)),
                dict(speaker=np.zeros((1, 192), np.float32)),
            ):
                np.savez_compressed(path, **{**data, **invalid})
                with self.assertRaisesRegex(ValueError, "private voice"):
                    Reference.read(root)

    def test_private_voice_never_routes_to_another_view_or_converter(self):
        ref = reference()
        for view in ("body", "face"):
            with self.assertRaises(ValueError):
                Voice.__new__(Voice).say("Hello.", avatar=view, reference=ref)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            ConversionWorker().apply("hello", ref)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            ConversionWorker(direct=True).apply(tone(), None)


class DirectVoice(unittest.TestCase):
    def test_cpu_acceleration_uses_private_request_buffers_and_returns_only_new_audio(self):
        speaker = reference()
        model, text, vocos = Mock(), Mock(), Mock()
        # Simulate the prompt prefix and a 120-frame reply.
        text.run.return_value = [np.zeros((1, 720, 1), dtype=np.float32)]
        vocos.run.return_value = [tone()]
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.gpu, engine.cpu, engine.flow = False, model, None
        engine.text, engine.vocos, engine.low, engine.vocab = text, vocos, "low", {"a": 1}
        for _ in range(2):
            request = Mock()
            request.infer.return_value = [np.zeros((1, 720, 100), dtype=np.float32)]
            model.create_infer_request.side_effect = [request]
            result = engine._generate("aaaa", speaker)
            self.assertEqual(len(result), RATE)
            self.assertGreater(request.infer.call_count, 1)
            conditioned = request.infer.call_args.args[0]["speech_condition"]
            np.testing.assert_array_equal(conditioned[:, :600], speaker.features)
            self.assertFalse(conditioned[:, 600:].any())
            self.assertEqual(vocos.run.call_args.args[1]["features"].shape, (1, 100, 120))
        self.assertEqual(model.create_infer_request.call_count, 2)

    def test_an_accelerated_cpu_error_uses_the_portable_model_for_the_same_voice(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.gpu, engine.cpu = False, Mock()
        engine._speak = Mock(side_effect=[RuntimeError("acceleration failed"), (tone(), np.arange(3))])
        with (
            patch.object(tts, "session") as load,
            self.assertLogs(level="WARNING"),
        ):
            speaker = reference()
            engine.apply("a", speaker)
        load.assert_called_once_with("fm_decoder")
        self.assertIsNone(engine.cpu)
        self.assertIs(engine._speak.call_args.args[1], speaker)

    @patch("call.portrait_voice.ProcessPoolExecutor")
    def test_crashed_gpu_child_is_replaced_once_and_receives_the_same_speaker(self, create):
        first, second = Mock(), Mock()
        create.side_effect = [first, second]
        first.submit.side_effect = [Mock(), BrokenProcessPool("device lost")]
        ref = reference()
        worker = ConversionWorker(direct=True)
        worker.prepare()
        with self.assertLogs(level="WARNING"):
            worker.apply("həlˈoʊ", ref)
        self.assertEqual(create.call_count, 2)
        first.shutdown.assert_called_once()
        self.assertEqual(first.submit.call_args_list[0].args[1:], (True, True))
        self.assertEqual(second.submit.call_args_list[0].args[1:], (False, True))
        self.assertEqual(second.submit.call_args.args[1:], ("həlˈoʊ", ref))
        worker.release()
        with self.assertRaisesRegex(ValueError, "closed"):
            worker.apply("həlˈoʊ", ref)

    def test_direct_reply_uses_its_own_timing_and_never_calls_a_stock_voice(self):
        voice = Voice.__new__(Voice)
        voice.direct = Mock()
        voice.lock = threading.Lock()
        voice.motion = Motion()
        voice.tokenizer = Mock()
        phones, wave, ref = "həlˈoʊ.", tone(), reference()
        voice.tokenizer.phonemize.return_value = phones
        voice.direct.apply.return_value = wave, alignment.approximate(phones, wave)
        voice.prepare(reference=ref)
        voice.direct.prepare.assert_called_once()
        speech = voice.say("Hello.", avatar="portrait", reference=ref, expression="smile")
        voice.direct.apply.assert_called_once_with(phones, ref)
        self.assertEqual(len(speech.frames), math.ceil(speech.duration * FPS))
        self.assertGreater(len(set(speech.frames)), 1)
        self.assertTrue(0 <= speech.accent[0] <= speech.accent[1] <= speech.accent[2] <= 1)
        # Only the intonation changes: the same sound, length and peak level.
        expected = prosody.apply(wave, "smile", text="Hello.")
        expected *= min(1.0, np.max(np.abs(wave)) / np.max(np.abs(expected)))
        self.assertEqual(len(speech.pcm), 2 * len(wave))
        self.assertEqual(speech.pcm, (expected * 32767).round().astype("<i2").tobytes())
        voice.direct.apply.side_effect = RuntimeError("private data")
        with self.assertLogs(level="WARNING") as logs, self.assertRaisesRegex(ValueError, "portrait"):
            voice.say("Hello.", avatar="portrait", reference=ref)
        self.assertNotIn("private data", str(logs.output))

    def test_bounded_windows_preserve_offsets_and_allow_short_phrases(self):
        for size in (1, 12, 87, 102, 103, 140, 200, 350, 500):
            for phones in (("həlˈoʊ. " * 80)[:size], "s" * size):
                parts = list(tts.chunks(phones))
                self.assertEqual("".join(parts), phones)
                for part in parts:
                    self.assertTrue(0 < len(part) <= tts.MAX_PHONES)
                    for count in (235, 600, 660):
                        speed = tts.length(len(part), 95, count, 4)
                        total = round(float(count * (1 + len(part) / 95) / speed))
                        self.assertGreaterEqual(total, count + 110)
                        self.assertLessEqual(total, tts.MAX_FRAMES)

    def test_gpu_retry_preserves_one_request_and_does_not_replace_the_speaker(self):
        ref = reference()
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.gpu = True
        engine._speak = Mock(side_effect=[RuntimeError(), (tone(), np.arange(3))])
        with (
            patch.object(tts, "session") as load,
            self.assertLogs(level="WARNING"),
        ):
            wave, times = engine.apply("a", ref)
        self.assertFalse(engine.gpu)
        load.assert_called_once_with("fm_decoder")
        self.assertEqual(len(times), 3)
        self.assertEqual(len(wave), RATE)
        self.assertEqual(engine._speak.call_count, 2)
        for attempt in engine._speak.call_args_list:
            self.assertIs(attempt.args[1], ref)

    def test_missing_words_retry_once_even_when_the_duration_looks_normal(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        speaker = reference()
        engine._generate = Mock(side_effect=[tone(), -tone()])
        sounds = "hiː wʌz"
        measured = alignment.approximate(sounds, tts.finish(-tone()))
        with patch.object(tts, "align", side_effect=[None, measured]):
            signal, ends = engine._speak(sounds, speaker)
        self.assertEqual(engine._generate.call_count, 2)
        engine._generate.assert_called_with(sounds, speaker, retry=True)
        np.testing.assert_array_equal(signal, tts.finish(-tone()))
        np.testing.assert_array_equal(ends, measured)

    def test_long_replies_keep_one_continuous_articulation_timeline(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine._generate = Mock(return_value=np.tile(tone(), 4))
        sounds = "həlˈoʊ. " * 28
        with patch.object(alignment, "_align", side_effect=ImportError()):
            signal, ends = engine._speak(sounds, reference())
        self.assertEqual(engine._generate.call_count, len(list(tts.chunks(sounds))))
        self.assertEqual(len(ends), len(sounds) + 2)
        self.assertTrue(np.all(np.diff(ends) >= 0))
        self.assertAlmostEqual(ends[-1] / 40, len(signal) / RATE)

    def test_trim_leave_articulation_and_fail_on_corrupt_speech(self):
        for x in [np.zeros(RATE), tone() * np.nan, tone()[:2000], tone()[None]]:
            with self.assertRaises(ValueError):
                tts.finish(x)
        pause = np.zeros(RATE, dtype=np.float32)
        x = tts.finish(np.concatenate([pause, tone(), pause, tone(), pause]))
        self.assertTrue(2 * RATE < len(x) < 3 * RATE)
        self.assertEqual(x.dtype, np.float32)
        self.assertLess(np.max(abs(x)), 0.92)
        self.assertFalse(np.any(x[-RATE // 12 :]))
        self.assertFalse(np.any(x[: RATE // 40]))

    def test_fallback_lip_sync_stays_on_the_audio_clock(self):
        phones = "ʤˈoʊ, bˈæŋ!"
        wave = np.concatenate([tone(), np.zeros(RATE // 3), tone()])
        with patch.object(alignment, "_align", side_effect=RuntimeError()):
            times = alignment.align(phones, wave)
        self.assertEqual(len(times), len(phones) + 2)
        self.assertTrue((np.diff(times) >= 0).all())
        self.assertGreater(times[phones.index("b")], 40)
        self.assertAlmostEqual(times[-1] / 40, len(wave) / RATE)
