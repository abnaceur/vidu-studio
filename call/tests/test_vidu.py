"""Protocol tests run entirely on loopback without a Vidu account."""

import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestServer
from call.vidu import ViduError, ViduStream


class LiveProtocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received = []
        self.audio = []
        self.created = []
        self.queries = 0
        self.fake_env = patch.dict(os.environ, {"VIDU_API_KEY": "local-fixture"})
        self.fake_env.start()
        self.addCleanup(self.fake_env.stop)
        self.provider = web.Application(client_max_size=6_000_000)
        self.provider.router.add_post("/component", self.create)
        self.provider.router.add_get("/lives/123456/stream", self.stream)
        self.provider.router.add_get("/info/123456", self.status)
        self.server = TestServer(self.provider, host="127.0.0.1")
        await self.server.start_server()
        self.vidu = ViduStream()
        self.vidu.API = str(self.server.make_url("/component"))
        self.vidu.STREAM = str(self.server.make_url("/lives")).replace("http:", "ws:")
        self.vidu.INFO = str(self.server.make_url("/info"))

    async def asyncTearDown(self):
        await self.vidu.close()
        await self.server.close()

    async def create(self, r):
        self.assertEqual(r.headers["Authorization"], "Token local-fixture")
        self.created.append(await r.json())
        return web.json_response(
            {
                "live": {"id": "123456", "model": "vidu-s3", "status": "waiting"},
                "client_secret": "stream-only",
                "managed_rtc": {
                    "provider": "agora",
                    "app_id": "sdk",
                    "user_id": "user",
                    "channel_id": "room",
                    "token": "scoped",
                    "unknown": "private",
                },
            }
        )

    async def stream(self, r):
        self.assertEqual(r.query["client_secret"], "stream-only")
        ws = web.WebSocketResponse()
        await ws.prepare(r)
        async for packet in ws:
            if packet.type == WSMsgType.BINARY:
                self.audio.append(packet.data)
                continue
            data = json.loads(packet.data)
            self.assertEqual(data["conn_id"], r.query["conn_id"])
            self.assertEqual(data["live_id"], "123456")
            self.received.append(data)
            if data["type"] == 1:
                ok = len(self.received) > 1
                await ws.send_json(
                    {
                        "type": 2,
                        "seq_id": data["seq_id"] + 1,
                        "payload": {
                            "conn_init_ack": {"success": ok, "error_code": "" if ok else "NOT_READY"}
                        },
                    }
                )
            if data["type"] == 5:
                await ws.close()
        return ws

    async def status(self, r):
        self.assertEqual(r.headers["Authorization"], "Token local-fixture")
        self.queries += 1
        return web.json_response({"live": {"status": "ending" if self.queries == 1 else "ended"}})

    async def test_component_lifecycle(self):
        rtc = await self.vidu.open()
        self.assertEqual(set(rtc), {"app_id", "user_id", "channel_id", "token"})
        self.assertNotIn("stream-only", json.dumps(rtc))
        body = self.created[0]
        self.assertEqual(body["model"], "vidu-s3")
        self.assertTrue(body["image_uri"].startswith("data:image/png;base64,"))
        self.assertFalse(body["managed_rtc"]["enable_recording"])
        pcm = bytes(range(128)) * 80
        await self.vidu.speech("Welcome, Nora.", pcm)
        await self.vidu.interrupt()
        self.assertTrue(await self.vidu.close())
        self.assertEqual([v["type"] for v in self.received], [1, 1, 10, 7, 5])
        self.assertEqual([v["seq_id"] for v in self.received], [1, 2, 3, 4, 5])
        self.assertEqual(self.received[2]["payload"]["text_msg"]["content"], "Welcome, Nora.")
        self.assertEqual([len(x) for x in self.audio], [4800, 4800, 640])
        self.assertEqual(b"".join(self.audio), pcm)
        self.assertEqual(self.queries, 2)

    async def test_no_media_before_ack(self):
        with self.assertRaises(ViduError):
            await self.vidu.speech("Hello", b"\0" * 100)
        self.vidu.ws = AsyncMock()
        self.vidu.ws.receive_json.return_value = {
            "type": 2,
            "seq_id": 2,
            "payload": {"conn_init_ack": {"success": "true"}},
        }
        with self.assertRaises(ViduError):
            await self.vidu.initialize()
        self.vidu.ws.send_bytes.assert_not_called()

    async def test_no_key_means_no_paid_session(self):
        with patch.dict(os.environ, {"VIDU_API_KEY": ""}):
            with self.assertRaises(ViduError):
                await self.vidu.open()
        self.assertFalse(self.created)
