"""Check avatar continuity and gesture timing in an isolated Chrome tab.

Run with python -m call.tests.browser_motion. No account, models, physical
devices or paid video session. Reuse Sami's recorded greeting for a
predictable audio clock when testing each of the speaking gestures.
"""

import argparse
import asyncio
import json
import shutil
import wave
from pathlib import Path

import numpy as np
from aiohttp.test_utils import TestServer
from call.direction import Line
from call.server import SYS, create_app
from call.tests.record_call import WATCH
from call.voice import MEDIA, RATE, Speech
from playwright.async_api import async_playwright

LAYOUT = json.loads((MEDIA / "motion.json").read_text())
PEAK = 0.93
CUES = ["nod-smile", "shake-serious", "tilt-curious", "steady-blink"]


class Voice:
    def prepare(self):
        pass

    def release(self):
        pass

    def say(self, text, *, focus, expression, avatar="face"):
        with wave.open(str(MEDIA / "welcome.wav"), "rb") as wav:
            assert wav.getframerate() == RATE
            return Speech(wav.readframes(3 * RATE), LAYOUT["intro"][:72], [0.7, PEAK, 1.1])


class Agent:
    async def open(self):
        pass

    async def close(self):
        pass

    async def reply(self, request):
        if request == "quiet":
            yield Line("", "nod", "neutral")
            return
        if request == "interruption":
            yield Line("Hi! I'm Sami.", "shake", "smile", "Sami")
            yield Line("Hi! I'm Sami.", "tilt", "serious", "Sami")
            return
        head, expression = request.split("-")
        yield Line("Hi! I'm Sami, your AI guide at 1122.", head, expression, "Sami")


async def check_captions(page):
    for w, h in [(1366, 768), (932, 430), (390, 844), (360, 640), (320, 570), (390, 442), (1280, 800)]:
        await page.set_viewport_size({"width": w, "height": h})
        safe = await page.evaluate("""()=>{
            const rect=id=>document.getElementById(id).getBoundingClientRect()
            const r=rect('picture'),cc=rect('captionRow'),head=rect('speaker')
            return [cc.top-r.bottom,cc.bottom-rect('tools').top,rect('tools').bottom,rect('sendForm').bottom,
                document.body.scrollWidth,document.body.scrollHeight,
                (head.x-r.x)/r.width,(head.y-r.y)/r.height,head.width/r.width,head.height/r.height]
        }""")
        assert safe[0] >= -1 and safe[1] <= 1, (w, h, safe)
        assert max(safe[2], safe[3], safe[5]) <= h + 1 and safe[4] <= w + 1, (w, h, safe)
        assert np.allclose(safe[6:], [290 / 1184, 5 / 896, 581 / 1184, 602 / 896], atol=0.001), (w, h, safe)


async def run(screens=None):
    if screens:
        screens.mkdir(parents=True, exist_ok=True)
    errors = []
    requested = []
    app = create_app(0, Voice(), None, agent=Agent)
    async with TestServer(app, host="127.0.0.1") as server, async_playwright() as pw:
        app[SYS]["port"] = server.port
        browser = await pw.chromium.launch(
            executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
            args=["--disable-background-networking", "--use-fake-device-for-media-stream"],
        )
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        page.set_default_timeout(30000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text[:160]) if m.type == "error" else None)
        page.on("request", lambda r: requested.append(r.url))
        await page.goto(str(server.make_url("/")))
        await page.evaluate("window.metrics = {active:[]}")
        await page.evaluate(WATCH)
        if screens:
            await page.screenshot(path=screens / "lobby.jpg")
        await page.click("#lobbyMic")
        await page.click("#join")
        await page.wait_for_selector("#speaker.show[data-turn=welcome]")
        await page.click("#cc")
        await page.wait_for_selector("#captions:visible")
        await check_captions(page)
        await page.wait_for_selector("body[data-state=listening]")

        async def ask(text):
            await page.fill("#question", text)
            await page.press("#question", "Enter")

        for cue in CUES:
            await page.evaluate("metrics.active.length=0")
            await ask(cue)
            await page.wait_for_selector("#speaker[data-turn=answer]")
            await page.wait_for_selector("body[data-state=listening]")
            rows = await page.evaluate("metrics.active")
            name = cue if cue != "steady-blink" else "blink-blink"
            peak = next(c["peak"] for c in LAYOUT["clips"] if c["name"] == name)
            directed = [row for row in rows if row[3] == name and row[6] and row[5] >= 0]
            assert directed, (cue, errors)
            closest = min(directed, key=lambda row: abs(row[2] - row[6] - PEAK))
            error = closest[2] - closest[6] - PEAK
            print(
                cue,
                "error at accent",
                round(error * 1000, 1),
                "ms, frame",
                closest[4],
                "target",
                peak,
                flush=True,
            )
            assert abs(error) < 0.1 and abs(closest[4] - peak) <= 2
            assert len({r[5] for r in rows if r[5] >= 0}) > 20
            assert await page.locator("#speaker.show").count() == 1

        await ask("quiet")
        await page.wait_for_selector("#speaker[data-turn=gesture][data-motion=nod-neutral]")
        await page.wait_for_selector("body[data-state=listening]")
        assert "nod-neutral" not in await page.locator("#messages").inner_text()
        await ask("interruption")
        await page.wait_for_selector("#speaker[data-turn=answer][data-motion=shake-smile]")
        await page.wait_for_timeout(280)
        if screens:
            await page.screenshot(path=screens / "speaking.jpg")
        await page.click("#stop")
        await page.wait_for_selector("body[data-state=listening]")
        await page.evaluate("metrics.active.length=0")
        await page.wait_for_timeout(3650)
        rows = await page.evaluate("metrics.active")
        assert rows and all(r[3] != "tilt-serious" for r in rows)
        assert all(row[5] == -1 for row in rows if row[0] > rows[0][0] + 200)
        assert {row[3] for row in rows} & {"rest-neutral", "breath-neutral", "attend-neutral"}
        assert await page.locator("#speaker.show").count() == 1
        assert await page.locator("#body,#listener").count() == 0
        assert not any(".mp4" in u or "desk" in u for u in requested)
        await page.click("#hangup")
        await page.wait_for_selector("#ended:visible")
        assert not errors, errors
        print("Speech, silent gestures, caption clearance and mid-speech recovery passed.")
        await browser.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--screens", type=Path)
    asyncio.run(run(cli.parse_args().screens))
