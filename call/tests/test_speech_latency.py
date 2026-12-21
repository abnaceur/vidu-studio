"""Speech scheduling and acceleration checks using synthetic data only."""

import asyncio
import tempfile
import threading
import unittest
from concurrent.futures import CancelledError, Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from call import portrait_alignment as alignment
from call import portrait_ctc as ctc
from call import portrait_cuda as cuda
from call import portrait_tts as tts
from call.direction import Line
from call.portrait_voice import ConversionWorker
from call.profiles import Profile
from call.server import Call
from call.voice import Speech


class LocalAlignment(unittest.TestCase):
    def test_resampling_retains_speech_and_filters_above_nyquist(self):
        t = np.arange(24001) / 24000
        for frequency in (1000, 11000):
            result = alignment._at_16khz(np.sin(t * (2 * np.pi * frequency)))
            self.assertEqual(len(result), 16001)
            expected = np.sin(np.arange(16001) * (2 * np.pi * 1000 / 16000))
            np.testing.assert_allclose(
                result[20:-20], expected[20:-20] if frequency == 1000 else 0, atol=0.005
            )

    def test_repeated_sounds_have_distinct_frames_and_a_real_pause(self):
        scores = np.full((26, 40), -25, np.float32)
        scores[:, 0] = -0.01
        for frame, sound in [(1, 3), (4, 3), (21, 4)]:
            scores[frame, sound] = 0
        bounds = ctc.boundaries(scores, [3, 3, 4])
        self.assertEqual(bounds.shape, (3, 2))
        self.assertTrue((np.diff(bounds.ravel()) >= 0).all())
        self.assertGreater(bounds[2, 0] - bounds[1, 1], 15)
        with self.assertRaises(ValueError):
            ctc.boundaries(scores[:2], [3, 3])

    def test_forcing_missing_words_is_not_a_successful_alignment(self):
        scores = np.zeros((40, 40), dtype=np.float32)
        scores[:, 1:5] = -14
        with self.assertRaises(ValueError):
            ctc.boundaries(scores, [1, 2, 3, 4, *range(5, 30)])

    def test_fallback_uses_the_same_audio_clock(self):
        with (
            patch.object(ctc, "model", return_value=None),
            patch.object(alignment, "_segments", return_value={"unit0": [(5, 30)]}) as align,
        ):
            ends = alignment._align("m", np.zeros(12000, np.float32))
        self.assertEqual(len(align.call_args.args[1]), 16000)
        np.testing.assert_allclose(ends, [2, 12, 20])


class SpeechWorker(unittest.TestCase):
    def test_cuda_cache_is_only_for_the_encoder_and_can_fall_back_to_the_original_graph(self):
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as folder, patch.object(tts, "MODELS", Path(folder)):
            for name in ("text_encoder", "fm_half", "vocos24"):
                (tts.MODELS / f"{name}.onnx").touch()
                (tts.MODELS / f"{name}.cuda.ort").touch()
            graph = Mock()
            graph.get_providers.return_value = ["CUDAExecutionProvider"]
            with patch.object(ort, "InferenceSession", return_value=graph) as load:
                for name in ("text_encoder", "fm_half", "vocos24"):
                    self.assertIs(tts.session(name, gpu=True), graph)
            self.assertEqual(
                [Path(c.args[0]).name for c in load.call_args_list],
                ["text_encoder.cuda.ort", "fm_half.onnx", "vocos24.onnx"],
            )
            with (
                patch.object(
                    ort, "InferenceSession", side_effect=[RuntimeError("old cache"), graph]
                ) as load,
                self.assertLogs(level="WARNING"),
            ):
                self.assertIs(tts.session("text_encoder", gpu=True), graph)
            self.assertEqual(Path(load.call_args.args[0]).name, "text_encoder.onnx")

    def test_native_decoder_validates_every_buffer_before_passing_pointers(self):
        decoder = cuda.NativeFlow.__new__(cuda.NativeFlow)
        decoder.close = SimpleNamespace(alive=True)
        decoder.handle = 1
        decoder.predict = Mock()
        x = np.zeros((1, 128, 100), np.float32)
        args = dict(x=x, text_condition=x, speech_condition=x, guidance_scale=3, t=0)
        for change in (
            dict(x=x.astype(np.float16)),
            dict(x=x[0]),
            dict(x=np.zeros((1, 1261, 100), np.float32)),
            dict(text_condition=x[:, :-1]),
            dict(speech_condition=x[:, :, :99]),
            dict(guidance_scale=4),
            dict(t=0.32),
        ):
            with self.assertRaises(ValueError):
                decoder.run(None, {**args, **change})
        decoder.predict.assert_not_called()
        decoder.predict.return_value = 1
        for step, time in enumerate(cuda.schedule()[:-1]):
            with self.assertRaises(RuntimeError):
                decoder.run(None, {**args, "t": time})
            self.assertEqual(decoder.predict.call_args.args[1:3], (128, step))

    def test_a_temporary_memory_shortage_does_not_pin_the_whole_call_to_cpu(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.gpu, engine.cpu = False, Mock()
        engine._stages = Mock()
        device = Mock()
        engine._gpu_flow = Mock(side_effect=[None, device])
        engine._speak = Mock()
        with patch.object(tts.time, "monotonic", return_value=20) as clock:
            engine.retry_gpu_at = 10
            engine.apply("a", None)
            engine.apply("b", None)
            self.assertFalse(engine.gpu)
            self.assertEqual(engine._gpu_flow.call_count, 1)
            clock.return_value = 45
            engine.apply("c", None)
        self.assertTrue(engine.gpu)
        self.assertIsNone(engine.cpu)
        self.assertIs(engine.flow, device)
        engine._stages.assert_called_once()

    def test_optional_build_failure_uses_the_portable_gpu_path(self):
        with (
            patch.object(cuda, "installed", return_value=True),
            patch.object(tts, "cuda_free_mb", return_value=1100),
            patch.object(cuda, "NativeFlow", side_effect=OSError()),
            patch.object(tts, "session") as load,
            self.assertLogs(level="WARNING"),
        ):
            self.assertIs(tts.DirectSpeech._gpu_flow(), load.return_value)
        load.assert_called_once_with("fm_half", gpu=True)

    def test_partial_gpu_upgrade_keeps_the_decoder_and_avoids_loading_a_second_copy(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.flow = flow = cuda.NativeFlow.__new__(cuda.NativeFlow)
        engine.gpu, flow.gpu_stages = True, False
        text, vocos = Mock(), Mock()
        engine._load_stages = Mock(return_value=(text, vocos))
        engine._gpu_flow, engine._warm_gpu = Mock(), Mock()
        with patch.object(tts, "cuda_free_mb", side_effect=[100, cuda.UPGRADE_MB]):
            engine._retry_gpu()
            self.assertFalse(flow.gpu_stages)
            engine._load_stages.assert_not_called()
            engine._retry_gpu()
        engine.pending_gpu.result(timeout=5)
        self.assertFalse(flow.gpu_stages)
        engine._finish_upgrade()
        self.assertIs(engine.flow, flow)
        self.assertTrue(flow.gpu_stages)
        self.assertIsNone(engine.retry_gpu_at)
        engine._gpu_flow.assert_not_called()
        engine._load_stages.assert_called_once_with(True)
        engine._warm_gpu.assert_called_once_with(None, text, vocos)

    def test_vulkan_recovery_waits_for_room_and_keeps_the_working_decoder_on_failure(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.flow = low = cuda.NativeFlow.__new__(cuda.NativeFlow)
        engine.gpu, low.vulkan, low.gpu_stages = True, True, False
        low.close, engine._warm_gpu = Mock(), Mock()
        text, vocos = Mock(), Mock()
        engine._load_stages = Mock(return_value=(text, vocos))
        fast = cuda.NativeFlow.__new__(cuda.NativeFlow)
        fast.gpu_stages = True
        engine._gpu_flow = Mock(side_effect=[None, fast])
        with patch.object(tts, "cuda_free_mb", side_effect=[cuda.GPU_STAGES_MB - 1, 500, 800]):
            engine._retry_gpu()
            engine._gpu_flow.assert_not_called()
            engine._retry_gpu()
            engine.pending_gpu.result(timeout=5)
            engine._finish_upgrade()
            self.assertIs(engine.flow, low)
            low.close.assert_not_called()
            engine._load_stages.assert_not_called()
            engine._retry_gpu()
            engine.pending_gpu.result(timeout=5)
            low.close.assert_not_called()
            engine._finish_upgrade()
        self.assertIs(engine.flow, fast)
        self.assertIsNone(engine.retry_gpu_at)
        low.close.assert_called_once()
        engine._warm_gpu.assert_called_once_with(fast, text, vocos)

    def test_ongoing_upgrade_never_delays_a_phrase_and_an_exception_keeps_the_old_voice(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.pending_gpu = future = Future()
        engine._speak = Mock(return_value="speech")
        engine._retry_gpu = Mock()
        engine.retry_gpu_at = 0
        self.assertEqual(engine.apply("a", None), "speech")
        engine._retry_gpu.assert_not_called()
        future.set_exception(RuntimeError("out of memory"))
        with self.assertLogs(level="WARNING"):
            self.assertEqual(engine.apply("b", None), "speech")
        self.assertIsNone(engine.pending_gpu)
        self.assertEqual(engine._speak.call_count, 2)

    def test_a_working_decoder_finishes_speech_before_starting_expensive_gpu_setup(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.flow = cuda.NativeFlow.__new__(cuda.NativeFlow)
        engine.gpu, engine.flow.gpu_stages, engine.retry_gpu_at = True, False, 0
        order = []
        engine._speak = lambda *_: order.append("audio")
        engine._retry_gpu = lambda: order.append("upgrade")
        engine.apply("a", None)
        self.assertEqual(order, ["audio", "upgrade"])

    def test_missing_vulkan_build_does_not_load_cuda_when_memory_is_scarce(self):
        with (
            patch.object(cuda, "installed", return_value=False) as available,
            patch.object(cuda.ctypes, "CDLL") as load,
            patch.object(tts, "session") as onnx,
        ):
            self.assertIsNone(tts.DirectSpeech._gpu_flow(cuda.VULKAN_MIN_MB))
        available.assert_called_once_with(tts.MODELS, cuda.VULKAN_LIBRARY)
        load.assert_not_called()
        onnx.assert_not_called()

    def test_memory_budget_selects_the_decoder_and_text_and_audio_devices(self):
        for free, streamed, gpu_stages in (
            (cuda.RESIDENT_MB, False, True),
            (cuda.RESIDENT_MB - 1, True, True),
            (cuda.GPU_STAGES_MB, True, True),
            (cuda.GPU_STAGES_MB - 1, True, False),
            (cuda.MIN_FREE_MB, True, False),
            (cuda.MIN_FREE_MB - 1, True, False),
            (cuda.VULKAN_MIN_MB, True, False),
            (cuda.VULKAN_MIN_MB - 1, None, False),
        ):
            with (
                self.subTest(free=free),
                patch.object(tts, "cuda_free_mb", return_value=free),
                patch.object(cuda, "installed", return_value=True),
                patch.object(tts, "MODELS") as models,
                patch.object(cuda.ctypes, "CDLL") as load,
                patch.object(np, "memmap"),
                patch.object(tts, "SpeechStage") as stage,
            ):
                (models / cuda.WEIGHTS).stat.return_value.st_size = cuda.WEIGHT_BYTES
                (models / "vocos24.onnx").is_file.return_value = True
                flow = tts.DirectSpeech._gpu_flow()
                if streamed is None:
                    self.assertIsNone(flow)
                    load.assert_not_called()
                    continue
                lib = load.return_value
                vulkan = free < cuda.MIN_FREE_MB
                self.assertEqual(flow.vulkan, vulkan)
                self.assertEqual(flow.streamed, streamed)
                self.assertEqual(bool(lib.create_streamed_engine.called), streamed and not vulkan)
                self.assertEqual(bool(lib.create_engine.called), not streamed or vulkan)
                engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
                engine.flow, engine.gpu = flow, True
                engine._stages()
                self.assertEqual([c.args[1] for c in stage.call_args_list], [gpu_stages, gpu_stages])
                flow.close()
                lib.destroy_engine.assert_called_once()

    def test_a_busy_vocoder_falls_back_once_without_replacing_the_main_decoder(self):
        gpu, cpu = Mock(), Mock()
        gpu.run.side_effect = RuntimeError("temporary failure")
        with (
            patch.object(tts, "session", side_effect=[gpu, cpu]) as load,
            patch.object(tts, "release_buffers"),
            self.assertLogs(level="WARNING"),
        ):
            stage = tts.SpeechStage("vocos24", True)
            for _ in range(2):
                self.assertIs(stage.run(["audio_24k"], {}), cpu.run.return_value)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(gpu.run.call_count, 1)
        self.assertEqual(cpu.run.call_count, 2)

    def test_interrupted_speech_does_not_retry_or_load_a_cpu_model(self):
        engine = tts.DirectSpeech.__new__(tts.DirectSpeech)
        engine.gpu, engine.stop = True, SimpleNamespace(value=1)
        with patch.object(tts, "session") as load, self.assertRaises(CancelledError):
            engine.apply("həlˈoʊ", None)
        load.assert_not_called()

    @patch("call.portrait_voice.ProcessPoolExecutor")
    @patch("call.portrait_voice.threading.Timer")
    def test_lobby_worker_is_adopted_on_join_and_expires_only_if_unused(self, timer, pool):
        worker = ConversionWorker(direct=True)
        worker.prepare(preview=True)
        timer.return_value.start.assert_called_once()
        worker.prepare()
        timer.return_value.cancel.assert_called_once()
        worker.prepare(preview=True)
        self.assertEqual(timer.call_count, 1)
        worker._expire()  # A delayed timer must not kill an active call.
        pool.return_value.shutdown.assert_not_called()
        self.assertEqual(pool.call_count, 1)
        worker.release()
        worker.prepare(preview=True)
        with patch("call.portrait_voice.threading.current_thread", return_value=timer.return_value):
            worker._expire()
        self.assertIsNone(worker.pool)
        self.assertEqual(pool.return_value.shutdown.call_count, 2)

    @patch("call.portrait_voice.ProcessPoolExecutor")
    def test_only_the_interrupted_job_receives_the_stop_signal(self, pool):
        worker = ConversionWorker(direct=True)
        worker.prepare()
        cancel = threading.Event()
        reference = tts.DirectReference("sample", None, None)
        job = Mock()
        job.done.return_value = False

        def during_inference(timeout=None):
            if timeout is not None:
                cancel.set()
                raise TimeoutError()
            self.assertTrue(worker.stop.value)
            raise CancelledError()

        job.result.side_effect = during_inference
        pool.return_value.submit.return_value = job
        with self.assertRaises(CancelledError):
            worker.apply("həlˈoʊ", reference, cancel=cancel)
        self.assertTrue(worker.stop.value)
        job.done.return_value = True
        job.result.side_effect = None
        worker.apply("naʊ", reference, cancel=threading.Event())
        self.assertFalse(worker.stop.value)
        worker.release()


class ConversationSpeech(unittest.IsolatedAsyncioTestCase):
    def room(self, voice):
        class Agent:
            async def reply(self, question):
                yield Line(question, expression=self.expression)

            async def close(self):
                pass

        profile = Profile("reed", "Reed", "portrait", "Guide", "Helps visitors", "Welcome")
        ws = SimpleNamespace(closed=False, send_json=AsyncMock())
        reference = tts.DirectReference("example", None, None)
        room = Call(
            {"voice": voice, "agent": Agent, "live": False}, ws, profile, "codex", reference=reference
        )
        room.agent.expression = "neutral"
        room.research = SimpleNamespace(
            command=AsyncMock(return_value=None),
            prepare=AsyncMock(side_effect=lambda n, text, **kw: text),
            finish=AsyncMock(),
            cancel=AsyncMock(),
            close=AsyncMock(),
        )
        return room

    async def test_local_greeting_can_play_while_the_conversation_provider_starts(self):
        voice = Mock()
        voice.say.return_value = Speech(bytes(4800), [1, 2])
        room = self.room(voice)
        connected, spoken = asyncio.Event(), asyncio.Event()
        room.agent.open = connected.wait

        async def record(packet):
            if packet["type"] == "speech":
                self.assertEqual(packet["id"], 0)
                spoken.set()

        room.ws.send_json.side_effect = record
        connection = asyncio.create_task(room.connect())
        try:
            await asyncio.wait_for(spoken.wait(), 5)
            self.assertFalse(connection.done())
        finally:
            connected.set()
            await connection
            await room.close()

    async def test_repeat_is_immediate_only_in_the_same_call_and_expression(self):
        voice = Mock()
        voice.say.return_value = Speech(bytes(4800), [1, 2])
        a, b = self.room(voice), self.room(voice)
        await a.run_turn(1, "Hello.")
        await a.run_turn(2, "Hello.")
        self.assertEqual(voice.say.call_count, 1)
        a.agent.expression = "smile"
        await a.run_turn(3, "Hello.")
        await b.run_turn(1, "Hello.")
        self.assertEqual(voice.say.call_count, 3)
        sent = [item.args[0]["type"] for item in a.ws.send_json.call_args_list]
        self.assertEqual(sent.count("speech"), 3)
        for i in range(20):
            await a.run_turn(i + 4, f"Phrase {i}.")
        self.assertEqual(len(a.phrases), 16)
        await a.close()
        self.assertFalse(a.phrases)
        self.assertEqual(len(b.phrases), 1)
        await b.close()

    async def test_interrupt_stops_the_thread_and_never_delivers_or_caches_stale_audio(self):
        started, stopped = threading.Event(), threading.Event()

        def say(phrase, *, cancel, **options):
            started.set()
            if cancel.wait(10):
                stopped.set()
            return Speech(bytes(4800), [1])

        room = self.room(SimpleNamespace(say=say))
        room.turn = asyncio.create_task(room.run_turn(1, "First."))
        self.assertTrue(await asyncio.to_thread(started.wait, 5))
        await room.stop()
        self.assertTrue(await asyncio.to_thread(stopped.wait, 5))
        self.assertFalse(room.phrases)
        self.assertNotIn("speech", [item.args[0]["type"] for item in room.ws.send_json.call_args_list])
        await room.close()
