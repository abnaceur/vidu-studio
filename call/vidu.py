"""Optional Vidu S3 Component Edition. Only synthetic replies go upstream."""

import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import secrets
import time
from urllib.parse import quote

import aiohttp

from .voice import MEDIA


class ViduError(Exception):
    pass


class ViduStream:
    API = "https://api.vidu.com/live/s_avatar/component"
    STREAM = "wss://api.vidu.com/live/v1/external-lives"
    INFO = "https://api.vidu.com/live/v1/lives"

    def __init__(self):
        self.avatar = "face"
        self.client = self.ws = self.watch = None
        self.live = None
        self.conn = secrets.token_hex(10)
        self.seq = 0
        self.initialized = False
        self.closed = asyncio.Event()

    async def control(self, kind, payload):
        self.seq += 1
        await self.ws.send_json(
            {
                "type": kind,
                "seq_id": self.seq,
                "live_id": self.live,
                "conn_id": self.conn,
                "payload": payload,
            }
        )

    async def open(self):
        key = os.environ.get("VIDU_API_KEY", "").strip()
        if not key:
            raise ViduError("A server-side Vidu API key is required for live rendering.")
        self.client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30, connect=12))
        portrait = "body/sami-desk.png" if self.avatar == "body" else "sami.png"
        body = {
            "model": "vidu-s3",
            "resolution": "720p",
            "managed_rtc": {"provider": "agora", "enable_recording": False},
            "image_uri": "data:image/png;base64,"
            + base64.b64encode((MEDIA / portrait).read_bytes()).decode(),
            "persona": "A friendly attentive AI guide on a fixed webcam. Maintain eye contact, "
            "natural short nods and accurate lip sync. Keep the navy polo and embroidered 1122 logo.",
        }
        payload = io.BytesIO(json.dumps(body).encode("utf-8"))
        async with self.client.post(
            self.API,
            data=payload,
            headers={"Authorization": "Token " + key, "Content-Type": "application/json"},
            allow_redirects=False,
        ) as result:
            if not 200 <= result.status < 300:
                raise ViduError(
                    f"Vidu couldn't start the video session (HTTP {result.status}). Check the key and credits."
                )
            data = await result.json()
        live = data.get("live", {})
        self.live = str(live.get("id") or "")
        if live.get("model") != "vidu-s3" or not self.live or not data.get("client_secret"):
            raise ViduError("Vidu did not return a valid S3 session.")
        self.ws = await self.client.ws_connect(
            f"{self.STREAM}/{quote(self.live, safe='')}/stream",
            params={"conn_id": self.conn, "client_secret": data["client_secret"]},
            autoping=True,
            max_msg_size=16 * 1024 * 1024,
        )
        async with asyncio.timeout(40):
            await self.initialize()
        self.watch = asyncio.create_task(self.listen())
        rtc = data.get("managed_rtc", {})
        subset = ("app_id", "channel_id", "user_id", "token")
        if rtc.get("provider") != "agora" or any(rtc.get(k) in (None, "") for k in subset):
            raise ViduError("The Vidu response is missing the video room credentials.")
        return {key: rtc[key] for key in subset}

    async def initialize(self):
        while True:
            await self.control(1, {"conn_init": {"version": 1}})
            msg = await self.ws.receive_json()
            ack = msg.get("payload", {}).get("conn_init_ack", {})
            if msg.get("type") != 2 or msg.get("seq_id") != self.seq + 1:
                raise ViduError("Vidu sent an unexpected handshake.")
            if ack.get("success") is True:
                self.initialized = True
                return
            if ack.get("error_code") != "NOT_READY":
                raise ViduError("Vidu declined the streaming session.")
            await asyncio.sleep(0.8)

    async def listen(self):
        try:
            async for msg in self.ws:
                if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get("type") == 6:
                    break
                if msg.type == aiohttp.WSMsgType.ERROR:
                    break
        finally:
            self.closed.set()

    async def speech(self, phrase, pcm):
        if not self.initialized or self.closed.is_set():
            raise ViduError("The live video session has ended.")
        if len(pcm) % 2:
            raise ValueError("Misaligned PCM")
        await self.control(
            10,
            {
                "text_msg": {
                    "msg_id": secrets.token_hex(8),
                    "content": phrase,
                    "timestamp": int(time.time() * 1000),
                }
            },
        )
        start = time.monotonic()
        for i in range(0, len(pcm), 4800):
            await asyncio.sleep(max(0.0, start + i / 48000 - time.monotonic()))
            await self.ws.send_bytes(pcm[i : i + 4800])

    async def interrupt(self):
        if self.initialized and self.ws and not self.ws.closed:
            await self.control(7, {})

    async def confirm_ended(self):
        key = os.environ.get("VIDU_API_KEY", "").strip()
        url = self.INFO + "/" + quote(self.live, safe="")
        try:
            async with asyncio.timeout(12):
                for delay in (0, 0.25, 0.5, 1, 1.5, 2, 3):
                    await asyncio.sleep(delay)
                    async with self.client.get(
                        url, headers={"Authorization": "Token " + key}, allow_redirects=False
                    ) as result:
                        if (
                            result.status == 200
                            and (await result.json()).get("live", {}).get("status") == "ended"
                        ):
                            return True
        except (TimeoutError, aiohttp.ClientError, ValueError):
            pass
        return False

    async def close(self):
        if not self.client or self.client.closed:
            return self.closed.is_set()
        if self.ws and not self.ws.closed:
            if self.initialized and not self.closed.is_set():
                with contextlib.suppress(Exception):
                    await self.control(5, {"hangup": {"hangup_reason": "client_hangup"}})
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.ws.close(), 3)
        if self.watch:
            self.watch.cancel()
            await asyncio.gather(self.watch, return_exceptions=True)
        try:
            confirmed = (not self.live) or await self.confirm_ended()
            if not confirmed:
                logging.warning("Vidu did not confirm termination. Check the session in the Vidu console.")
            return confirmed
        finally:
            await self.client.close()
            self.closed.set()
