import json
import subprocess
import sys
import tempfile
import unittest
import wave
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import avatar
import finish


class AudioTests(unittest.TestCase):
    def test_padding(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = (Path(folder) / s for s in ["in.wav", "out.wav"])
            pcm = b"\x02\x00" * 25100
            with wave.open(str(a), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", "uncompressed"))
                f.writeframes(pcm)
            avatar.prepare_speech(a, b)
            self.assertEqual(avatar.check_wav(b), 1.5)
            with wave.open(str(b), "rb") as f:
                data = f.readframes(f.getnframes())
            self.assertEqual(data, pcm.ljust(72000, b"\0"))

    def test_long_recording_does_not_truncate(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "long.wav"
            with wave.open(str(a), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", "uncompressed"))
                f.writeframes(b"\x00\x00" * 243000)
            with self.assertRaisesRegex(ValueError, "10 seconds"):
                avatar.prepare_speech(a, Path(folder) / "short.wav")


class InferenceTests(unittest.TestCase):
    def test_completed_stream_and_nested_video(self):
        done = avatar.read_result(
            [
                "event: heartbeat",
                "data: null",
                "",
                "event: complete",
                'data: [{"video":{"url":"clip"}},"metrics"]',
            ]
        )
        self.assertEqual(done, ("clip", "metrics"))
        self.assertEqual(avatar.read_result(["event: complete", 'data: [{"url":"clip"}]']), ("clip", None))

    def test_quota_and_disconnection_are_not_success(self):
        with self.assertRaisesRegex(avatar.FailedJob, "quota"):
            avatar.read_result(["event: error", 'data: {"error":"quota exceeded"}'])
        with self.assertRaisesRegex(RuntimeError, "ended"):
            avatar.read_result(["event: heartbeat", "data: null"])

    def test_resume_and_result_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "job.event"
            cache.write_text("event-42")
            result = cache.with_suffix(".result")
            part = Path(folder) / "clip.mp4"
            client = MagicMock()
            base, endpoint = avatar.SPACES["townbox"]
            args = (
                client,
                base,
                base + "/gradio_api",
                endpoint,
                "townbox",
                None,
                None,
                "test",
                4,
                42,
                part,
                cache,
            )
            result.write_text(json.dumps(["https://example.org/gradio_api/file=bad", None]))
            with self.assertRaisesRegex(RuntimeError, "unexpected result"):
                avatar.space_job(*args)
            client.get.assert_not_called()
            result.write_text(json.dumps([base + "/gradio_api/file=test.mp4", "metrics"]))
            body = client.get.return_value.__enter__.return_value
            body.ok = True
            body.is_redirect = False
            body.iter_content.return_value = [b"one", b"two"]
            self.assertEqual(avatar.space_job(*args), "metrics")
            self.assertEqual(part.read_bytes(), b"onetwo")
            client.post.assert_not_called()

    def test_real_takes_and_offline_reuse(self):
        fixture = ROOT / "takes"
        args = SimpleNamespace(
            image=ROOT / "assets/presenter.png", audio=None, take="main", backend="townbox", force=False
        )
        with tempfile.TemporaryDirectory() as folder, patch.object(avatar, "hosted") as remote:
            avatar.render(args, fixture, Path(folder), Path(folder))
            remote.assert_not_called()
        for name in ("open", "close"):
            m = json.loads((fixture / (name + ".json")).read_text())
            size = avatar.validate(fixture / (name + ".mp4"), m["duration"])
            self.assertEqual(int(size["nb_frames"]), round(24 * m["duration"]) + 1)

    def test_local_command_uses_single_argument_per_path_and_prompt(self):
        cmd = avatar.local_command(
            Path("model location"), Path("a b.png"), Path("snd.wav"), "one, then two", 6.5, Path("res.mp4")
        )
        self.assertEqual(cmd[:4], ["bash", "model location/scripts/run_avatar.sh", "--variant", "mini"])
        self.assertEqual(cmd[cmd.index("--prompt") + 1], "one, then two")
        self.assertEqual(cmd[cmd.index("--image") + 1], "a b.png")
        self.assertEqual(cmd[cmd.index("--duration") + 1], "6.5")

    def test_local_preflight(self):
        with (
            patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="1")),
            self.assertRaisesRegex(RuntimeError, "four NVIDIA"),
        ):
            avatar.check_gpu_host()
        with patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="4")):
            avatar.check_gpu_host()


class EditTests(unittest.TestCase):
    def test_inputs_and_timing(self):
        finish.validate_inputs(ROOT / "takes")
        for short, frames, count in [(False, 672, 14), (True, 360, 7)]:
            scenes, cues = finish.sequence(short)
            self.assertEqual(round(sum(s["duration"] for s in scenes) * finish.FPS), frames)
            self.assertEqual(len(cues), count)
            for a, b, copy, accent in cues:
                self.assertTrue(0 <= a < b <= frames / finish.FPS)
                self.assertIn(accent, copy)
            self.assertTrue(all(p[1] <= n[0] for p, n in pairwise(cues)))
            self.assertIn("1122.academy", cues[-1][2])

    def test_invalid_cut_is_rejected(self):
        with (
            patch.dict(finish.EDIT, {"short": [{"id": "open", "first": 198, "frames": 15}]}),
            self.assertRaisesRegex(ValueError, "Invalid source range"),
        ):
            finish.sequence(True)

    def test_subtitle_timestamp_rounding(self):
        self.assertEqual(finish.stamp(59.9996), "00:01:00,000")
        self.assertEqual(finish.stamp(1 / 24), "00:00:00,042")
