import asyncio
import base64
import hashlib
import json
import struct
import threading
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

import numpy as np
from aiohttp import ClientSession, WSMsgType
from aiohttp.test_utils import TestServer
from call.agent import Agent, AgentError, phrases
from call.direction import SCHEMA, Line
from call.server import SYS, create_app
from call.voice import MEDIA, Listener, Motion, Speech, normalize_for_speech, normalize_transcript


class Assets(unittest.TestCase):
    def test_recognizer_falls_back_on_gpu_failure_and_skips_busy_drafts(self):
        listener = Listener.__new__(Listener)
        listener.lock = threading.Lock()
        listener.early = True
        listener._load = MagicMock()
        listener._recognize = MagicMock(side_effect=[RuntimeError("device busy"), "Hello."])
        pcm = np.full(16000, 3000, dtype="<i2").tobytes()
        with listener.lock:
            self.assertIsNone(listener.hear(pcm, draft=True))
        listener._recognize.assert_not_called()
        with self.assertLogs(level="WARNING"):
            self.assertEqual(listener.hear(pcm), "Hello.")
        self.assertFalse(listener.early)
        listener._load.assert_called_once_with("cpu")
        self.assertEqual(listener.hear(bytes(32000)), "")

    def test_joined_spoken_address_requires_the_same_letters_on_second_pass(self):
        listener = Listener.__new__(Listener)
        listener.lock = MagicMock()
        pcm = np.full(16000, 3100, dtype="<i2").tobytes()
        for words, expected in (
            (["opendocs.example.org", "Open docs.example.org."], "Open docs.example.org."),
            (["opendocs.example.org", "Open docs.other.org."], "opendocs.example.org"),
            (["OpenAI.com"], "OpenAI.com"),
            (["Open docs.sample.com."], "Open docs.sample.com."),
        ):
            listener._transcribe = MagicMock(side_effect=words)
            self.assertEqual(listener.hear(pcm), expected)
            self.assertEqual(listener._transcribe.call_count, len(words))

    def test_matching_model_and_portrait(self):
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        for folder in (MEDIA, MEDIA / "dialogue"):
            record = json.loads((folder / "presenter.json").read_text())
            self.assertEqual(record["model"], "GensPI/Vidu-S3 Avatar Mini")
            self.assertEqual(record["portrait_sha256"], digest(MEDIA / "sami.png"))
            self.assertEqual(record["sha256"], digest(folder / "presenter.mp4"))
            self.assertEqual((record["width"], record["height"]), (1184, 896))

    def test_motion_follows_sounds(self):
        motion = Motion()

        def frames(sounds):
            return motion.sequence(sounds, np.arange(1, len(sounds) + 3) * 4, 0, 0.7)

        closed = frames("mmmmm")
        voiced = frames("aʊweɪ")
        self.assertEqual(len(voiced), 17)
        self.assertGreater(len(set(voiced)), 4)
        self.assertLess(motion.poses[closed][:, 0].mean(), 0.15)
        self.assertGreater(motion.poses[voiced][:, 0].max(), 0.5)
        for a, b in zip(voiced, voiced[1:], strict=False):
            self.assertTrue(np.isfinite(motion.cost[a, b]))
        self.assertEqual(voiced[-1], 0)

    def test_portrait_closes_lips_during_an_acoustic_pause(self):
        motion = Motion()
        signal = np.full(48000, 0.08, dtype=np.float32)
        signal[16000:30000] = 0.001
        path = motion.sequence("aːmaː", [2, 21, 51, 56, 73, 80, 80], 0, 2, signal=signal)
        self.assertEqual(path[17:29], [0] * 12)
        self.assertGreater(motion.poses[path[3:12], 0].max(), 0.5)
        self.assertGreater(motion.poses[path[33:44], 0].max(), 0.5)
        self.assertTrue(all(np.isfinite(motion.cost[a, b]) for a, b in zip(path, path[1:], strict=False)))

    def test_utterances(self):
        parts, pending = phrases("No degree needed, Nora. Try apply.1122.academy. Wel")
        self.assertEqual(parts, ["No degree needed, Nora.", "Try apply.1122.academy."])
        self.assertEqual(pending, "Wel")
        self.assertEqual(phrases("Hello there!", final=True), (["Hello there!"], ""))
        self.assertIn(
            "apply dot Eleven Twenty-Two dot academy", normalize_for_speech("https://apply.1122.academy")
        )
        self.assertEqual(normalize_transcript("eleven twenty two academy"), "1122 academy")
        self.assertEqual(normalize_transcript("It's 11:22"), "It's 11:22")
        self.assertEqual(normalize_transcript("Could we run a pilot? //"), "Could we run a pilot?")
        self.assertEqual(normalize_transcript("Show me the Chatbot. // // // //"), "Show me the Chatbot.")
        self.assertEqual(
            normalize_transcript("Use https://example.test/a//"), "Use https://example.test/a//"
        )
        utterance = (
            "AI could draft from approved samples, and teachers could track review time and corrections."
        )
        chunks, _ = phrases(utterance, final=True)
        self.assertEqual(" ".join(chunks), utterance)
        self.assertTrue(all(len(part.split()) >= 4 for part in chunks))
        long = " ".join(["questions"] * 57)
        pieces, rest = phrases(long, final=True)
        self.assertEqual(" ".join(pieces), long)
        self.assertFalse(rest)
        self.assertTrue(all(len(p) <= 88 for p in pieces))


class AgentProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_routing_and_interrupt(self):
        agent = Agent()
        agent.thread = "t"

        async def rpc(name, params, *args):
            if name == "turn/start":
                self.assertEqual(params["input"][0]["text"], "question")
                self.assertEqual(params["outputSchema"], SCHEMA)
                correct = json.dumps(
                    {"lines": [{"head": "nod", "expression": "smile", "focus": "right", "text": "right"}]}
                )
                agent.current.put_nowait(("item/agentMessage/delta", {"turnId": "stale", "delta": "wrong"}))
                agent.current.put_nowait(
                    ("item/agentMessage/delta", {"turnId": "current", "delta": correct})
                )
                return {"turn": {"id": "current"}}
            return {}

        agent.rpc = AsyncMock(side_effect=rpc)
        stream = agent.reply("question")
        self.assertEqual(await anext(stream), Line("right", "nod", "smile", "right"))
        await stream.aclose()
        agent.rpc.assert_awaited_with("turn/interrupt", {"threadId": "t", "turnId": "current"}, 2)

    async def test_redacted_errors(self):
        agent = Agent()

        async def send(name, params, *a):
            agent.current.put_nowait(("error", {"error": "401 sensitive details"}))
            return {"turn": {"id": "1"}}

        agent.rpc = send
        with self.assertRaises(AgentError) as err:
            await anext(agent.reply("test"))
        self.assertIn("codex login", str(err.exception))
        self.assertNotIn("sensitive", str(err.exception))

    async def test_approval_requests_refused(self):
        agent = Agent()

        async def lines():
            yield b'{"id":7,"method":"item/commandExecution/requestApproval","params":{}}\n'

        agent.process = MagicMock(stdout=lines())
        agent._write = AsyncMock()
        await agent._receive()
        response = agent._write.await_args.args[0]
        self.assertIn("error", response)
        self.assertEqual(response["id"], 7)


class SimulatedVoice:
    def prepare(self):
        pass

    def release(self):
        pass

    def say(self, phrase, *, focus, expression, avatar="face"):
        return Speech(b"\x2e\x00" * 2400, [0, 1, 2], [0.0, 0.04, 0.095])


class SimulatedListener:
    def hear(self, pcm):
        return "I am Nora." if any(pcm) else ""


class SimulatedAgent:
    def __init__(self):
        self.history = []

    async def open(self):
        pass

    async def reply(self, question):
        if question == "wait":
            await asyncio.Event().wait()
        self.history.append(question)
        if question == "just nod":
            yield Line("", "nod")
            return
        yield Line("Hello, Nora." if len(self.history) == 1 else "Yes, Nora.", "nod", "smile", "Nora")

    async def close(self):
        self.history.clear()


class LocalServer(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = create_app(0, SimulatedVoice(), SimulatedListener(), agent=SimulatedAgent)
        self.server = TestServer(self.app, host="127.0.0.1")
        await self.server.start_server()
        self.app[SYS]["port"] = self.server.port
        self.client = ClientSession()
        self.base = f"http://127.0.0.1:{self.server.port}"

    async def asyncTearDown(self):
        await self.client.close()
        await self.server.close()

    async def open(self):
        ws = await self.client.ws_connect(self.base + "/ws", origin=self.base)
        self.assertEqual((await ws.receive_json())["type"], "ready")
        return ws

    async def collect(self, ws):
        result = []
        async with asyncio.timeout(3):
            while True:
                event = await ws.receive_json()
                result.append(event)
                if event["type"] in ("complete", "silent", "error"):
                    return result

    async def test_sharing_controls_still_work_at_the_conversation_limit(self):
        ws = await self.open()
        try:
            call = next(iter(self.app[SYS]["calls"]))
            call.recent = [time.monotonic()] * 24
            await ws.send_json({"type": "say", "id": 1, "text": "Another question"})
            self.assertEqual((await self.collect(ws))[-1]["type"], "error")
            self.app[SYS]["listener"].hear = lambda _: "Stop sharing."
            await ws.send_bytes(struct.pack("<I", 2) + b"\x01\x02" * 8000)
            events = await self.collect(ws)
            self.assertEqual(events[-1]["type"], "complete")
            self.assertTrue(any(e.get("state") == "closed" for e in events))
            await ws.send_json({"type": "say", "id": 3, "text": "Close the Brave tab."})
            self.assertEqual((await self.collect(ws))[-1]["type"], "complete")
            self.assertEqual(len(call.recent), 24)
        finally:
            await ws.close()

    async def test_private_routes_and_origin(self):
        async with self.client.get(self.base + "/") as r:
            self.assertEqual(r.status, 200)
            self.assertIn("frame-ancestors 'none'", r.headers["Content-Security-Policy"])
        for path in [
            "/media/../guide.txt",
            "/.env",
            "/call/agent.py",
            "/media/dialogue/voice.wav",
            "/media/body.mp4",
            "/media/listening.mp4",
            "/media/sami-desk.png",
            "/media/rig/head.mkv",
            "/media/face/other.webp",
            "/sdk/agora.js",
        ]:
            async with self.client.get(self.base + path) as r:
                self.assertEqual(r.status, 404)
        async with self.client.get(self.base + "/status", headers={"Host": "example.test"}) as r:
            self.assertEqual(r.status, 403)
        async with self.client.get(self.base + "/ws", headers={"Origin": "https://example.test"}) as r:
            self.assertEqual(r.status, 403)

    async def test_two_turns_and_new_call(self):
        ws = await self.open()
        try:
            await ws.send_bytes(struct.pack("<I", 1) + b"\x01\x02" * 8000)
            events = await self.collect(ws)
            self.assertIn("heard", [e["type"] for e in events])
            voice = next(e for e in events if e["type"] == "speech")
            self.assertEqual(voice["text"], "Hello, Nora.")
            early = next(e for e in events if e["type"] == "text")
            self.assertEqual(early["cues"], [voice["cue"]])
            self.assertLess(events.index(early), events.index(voice))
            self.assertEqual(voice["cue"], {"head": "nod", "expression": "smile"})
            self.assertEqual(voice["accent"], [0.0, 0.04, 0.095])
            self.assertEqual([m["delta"] for m in events if m["type"] == "text"], ["Hello, Nora."])
            self.assertEqual(len(base64.b64decode(voice["pcm"])), 4800)
            await ws.send_json({"type": "say", "text": "Remember?", "id": 2})
            events = await self.collect(ws)
            self.assertEqual(events[-2]["text"], "Yes, Nora.")
        finally:
            await ws.close()
        other = await self.open()
        try:
            await other.send_json({"type": "say", "id": 1, "text": "New conversation"})
            self.assertEqual((await self.collect(other))[-2]["text"], "Hello, Nora.")
        finally:
            await other.close()

    async def test_silent_gesture(self):
        ws = await self.open()
        try:
            await ws.send_json({"type": "say", "id": 1, "text": "just nod"})
            events = await self.collect(ws)
            self.assertEqual([e["type"] for e in events], ["thinking", "gesture", "complete"])
            self.assertEqual(events[1]["cue"], {"head": "nod", "expression": "neutral"})
        finally:
            await ws.close()

    async def test_interrupt_and_retry(self):
        ws = await self.open()
        try:
            await ws.send_json({"type": "say", "id": 1, "text": "wait"})
            self.assertEqual((await ws.receive_json())["type"], "thinking")
            await ws.send_json({"type": "interrupt"})
            self.assertEqual((await ws.receive_json())["type"], "interrupted")
            await ws.send_json({"type": "say", "id": 2, "text": "Now"})
            events = await self.collect(ws)
            self.assertTrue(all(e["id"] == 2 for e in events))
            self.assertEqual(events[-1]["type"], "complete")
            await ws.send_json({"type": "hangup"})
            self.assertEqual((await ws.receive()).type, WSMsgType.CLOSE)
        finally:
            await ws.close()

    async def test_draft_waits_for_commit_and_never_runs_a_partial_request(self):
        listener = self.app[SYS]["listener"]
        listener.early = True
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def recognize(pcm, **kw):
            loop.call_soon_threadsafe(started.set)
            return "partial" if pcm[0] == 1 else "finished"

        listener.hear = recognize
        ws = await self.open()
        try:
            call = next(iter(self.app[SYS]["calls"]))
            await ws.send_bytes(struct.pack("<II", 0, 1) + b"\x01\x02" * 8000)
            await asyncio.wait_for(started.wait(), 3)
            self.assertEqual(call.agent.history, [])
            await ws.send_bytes(struct.pack("<II", 0, 2) + b"\x02\x01" * 8000)
            await ws.send_json({"type": "speechEnd", "id": 1})
            self.assertEqual((await ws.receive_json())["type"], "silent")
            await ws.send_json({"type": "speechEnd", "id": 2})
            messages = await self.collect(ws)
            self.assertEqual([m["text"] for m in messages if m["type"] == "heard"], ["finished"])
            self.assertEqual(call.agent.history, ["finished"])
            self.assertIsNone(call.draft)
        finally:
            await ws.close()

    async def test_early_transcript_is_reused_and_interrupt_invalidates_next_draft(self):
        listener = self.app[SYS]["listener"]
        listener.early = True
        listener.hear = MagicMock(return_value="Hello Nora")
        ws = await self.open()
        try:
            await ws.send_bytes(struct.pack("<II", 0, 1) + bytes(16000))
            await ws.send_json({"type": "speechEnd", "id": 1})
            messages = await self.collect(ws)
            self.assertEqual(messages[1]["text"], "Hello Nora")
            listener.hear.assert_called_once_with(bytes(16000), draft=True)
            await ws.send_bytes(struct.pack("<II", 0, 2) + bytes(16000))
            await ws.send_json({"type": "interrupt"})
            self.assertEqual((await ws.receive_json())["type"], "interrupted")
            await ws.send_json({"type": "speechEnd", "id": 2})
            self.assertEqual((await ws.receive_json())["type"], "silent")
        finally:
            await ws.close()

    async def test_bad_messages_and_silence(self):
        ws = await self.open()
        try:
            for data in ({"type": "say", "text": "a" * 701, "id": 1}, [], {"type": "say", "text": None}):
                await ws.send_json(data)
                self.assertEqual((await ws.receive_json())["type"], "error")
            await ws.send_bytes(b"x")
            self.assertEqual((await ws.receive_json())["type"], "error")
            await ws.send_bytes(struct.pack("<I", 2) + bytes(21000))
            self.assertEqual((await self.collect(ws))[-1]["type"], "silent")
        finally:
            await ws.close()
