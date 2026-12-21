"""Check the live mode UI with a local fake publisher and no account access.
Run from the repository root using python -m call.tests.browser_room.
"""

import asyncio
import shutil
import wave

from aiohttp.test_utils import TestServer
from call.direction import Line
from call.server import SYS, create_app
from call.voice import Speech
from playwright.async_api import async_playwright


def check_speech():
    with wave.open("call/tests/fixtures/first.wav", "rb") as f:
        return f.readframes(8000)


class Voice:
    def prepare(self):
        pass

    def release(self):
        pass

    def say(self, txt, *, focus, expression, avatar="face"):
        return Speech(check_speech(), [0] * 9)


class Agent:
    async def open(self):
        pass

    async def close(self):
        pass

    async def reply(self, q):
        yield Line("A test reply.")


class Service:
    calls = []

    def __init__(self):
        self.closed = asyncio.Event()

    async def open(self):
        return dict(app_id="fake", channel_id="test-room", token="scoped", user_id="actor2")

    async def speech(self, text, pcm):
        self.calls.append((text, len(pcm)))
        await asyncio.sleep(len(pcm) / 48000)

    async def interrupt(self):
        self.calls.append("interrupted")

    async def close(self):
        self.closed.set()
        self.calls.append("ended")
        return True


rtc = """window.AgoraRTC = {
 setLogLevel(){}, disableLogUpload(){},
 createClient(){return {
  on(event,f){ if (event==='user-published') this.publish = f },
  async subscribe(){},
  async join(app, room, token, user){
    if ([app,room,token,user].join(' ')!=='fake test-room scoped actor2') throw Error('bad args')
    const media = document.createElement('canvas')
    media.width=592
    media.height=448
    const paint = media.getContext('2d')
    const image = document.getElementById('poster')
    await image.decode()
    const stream=media.captureStream(24)
    this.frames=setInterval(()=>{
      paint.drawImage(image,0,0,592,448)
      paint.fillText(String(performance.now()), 3, 24)
    },42)
    await this.publish({videoTrack:{getMediaStreamTrack:()=>stream.getVideoTracks()[0]}}, "video")
    const ctx=window.ac = new AudioContext()
    const dest=ctx.createMediaStreamDestination()
    await this.publish({audioTrack:{getMediaStreamTrack:()=>dest.stream.getAudioTracks()[0]}}, "audio")
  },
  async leave(){clearInterval(this.frames);window.left=true}
 }}
}"""


async def main():
    Service.calls.clear()
    app = create_app(0, Voice(), None, live=True, agent=Agent, stream=Service)
    async with TestServer(app, host="127.0.0.1") as server, async_playwright() as pw:
        app[SYS]["port"] = server.port
        base = "http://127.0.0.1:" + str(server.port)
        browser = await pw.chromium.launch(
            executable_path=shutil.which("google-chrome"), args=["--use-fake-device-for-media-stream"]
        )
        page = await browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: print(m.text[:190]) if m.type == "error" else None)
        await page.route(
            "**/*",
            lambda route: route.continue_() if route.request.url.startswith(base + "/") else route.abort(),
        )
        await page.goto(base)
        await page.add_script_tag(url=base + "/sdk/agora.js")
        assert await page.evaluate("typeof window.AgoraRTC.createClient") == "function"
        await page.evaluate(rtc)
        await page.click("#lobbyMic")
        await page.click("#join")
        await page.wait_for_selector("#remote.show", timeout=18000)
        await page.wait_for_selector("#stop:visible")
        await page.click("#stop")
        await page.fill("#question", "Test conversation")
        await page.click("#send")
        await page.wait_for_selector('#messages :text("A test reply.")')
        await page.wait_for_selector("body[data-state=listening]")
        await page.click("#hangup")
        await page.wait_for_selector('#ended :text("Call ended")')
        print(
            "Room left",
            await page.evaluate("window.left"),
            "browser errors",
            errors,
            "provider events",
            Service.calls,
        )
        assert not errors and Service.calls.count("ended") == 1
        assert ("A test reply.", 16000) in Service.calls and "interrupted" in Service.calls
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
