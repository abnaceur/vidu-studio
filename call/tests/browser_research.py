"""Run the call UI and isolated Brave renderer against offline fixtures.

No web requests, account sign-in, voice weights or microphone are required.
Use python -m call.tests.browser_research with Brave installed.
"""

import asyncio
import base64
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestServer
from call.admin import STUDIO
from call.brave import FOCUS_HEADING, executable
from call.direction import Line
from call.public_web import PublicReader
from call.research import Source
from call.server import SYS, create_app
from call.tests.browser_admin import TestVoice
from call.tests.record_call import BRIDGE
from playwright.async_api import async_playwright, expect

LINKS = ("https://guide.example.org/course", "https://classes.example.org/dates")
PAGES = ("Course overview", "Learning calendar")
QUESTION = "Show me the second source."
REPLY = (
    "The public page describes a course run in small groups.",
    "Participants get personal feedback in an accessible format.",
    "A practical example is working in pairs to test a prototype.",
    "The instructor can spot misunderstandings and review the test results.",
    "A useful next step is to check the public course dates.",
)


class Model:
    def __init__(self, *args):
        pass

    async def open(self):
        pass

    async def close(self):
        pass

    async def structured(self, question, schema):
        return {"links": [], "topic": "course options for teenagers", "notes": False}

    async def reply(self, prompt):
        if isinstance(prompt, dict):
            if "second source" in prompt["currentCallerMessage"]:
                assert "Learning calendar" in prompt["referenceMaterial"][0]["title"]
            if "Find course" in prompt["currentCallerMessage"]:
                assert "Accessible workshops" in prompt["referenceMaterial"][0]["evidence"]
        for sentence in REPLY:
            yield Line(sentence)


async def check_heading_position(page):
    await page.set_content("""<!doctype html>
        <style>body{margin:0} header,nav{position:sticky;background:white;z-index:2}
        header{top:0;height:60px} nav{top:60px;height:42px} section{height:1000px}</style>
        <header>Site</header><nav>Page</nav><section></section><h2>Topic</h2><section></section>""")
    heading = page.locator("h2")
    await heading.evaluate(FOCUS_HEADING)
    assert 102 <= (await heading.bounding_box())["y"] <= 125
    # Respect a larger spacing if the website already provides it.
    await heading.evaluate("node => node.style.scrollMarginTop = '150px'")
    await heading.evaluate(FOCUS_HEADING)
    assert abs((await heading.bounding_box())["y"] - 150) <= 1  # Scroll positions round to a pixel.


async def exercise(page, base, lookup, visits):
    await check_heading_position(page)
    errors = []
    packets = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("websocket", lambda ws: ws.on("framereceived", lambda raw: packets.append(raw[:115])))
    page.set_default_timeout(18000)
    await page.add_init_script(BRIDGE)
    await page.goto(base)
    await page.click("#join")
    await page.wait_for_selector("#speaker.show")
    await page.click("#webNext")
    await page.fill("#question", "Find course options for teenagers.")
    await page.press("#question", "Enter")
    await expect(page.locator(".webSource")).to_have_count(2)
    assert await page.is_hidden("#webStage")
    assert await page.get_attribute("#webNext", "aria-pressed") == "false"
    assert await page.locator(".webSource a").first.get_attribute("href") == LINKS[0]
    assert "useful next step" in await page.locator(".assistant p").last.text_content()
    assert any('"progress": true' in packet or '"progress":true' in packet for packet in packets)
    await page.click(".webSource:first-child button")
    await page.wait_for_selector("#screenFrame:visible")
    await expect(page.locator("#screenURL")).to_have_attribute("href", LINKS[0])
    assert (await page.locator("#screenFrame").get_attribute("src")).startswith("data:image/jpeg;base64,")
    for w, h in [(320, 640), (390, 844), (768, 1024), (932, 430), (1366, 768)]:
        await page.set_viewport_size({"width": w, "height": h})
        await page.wait_for_timeout(80)
        assert await page.evaluate("""() => {
            const rect = id=>document.getElementById(id).getBoundingClientRect()
            return document.documentElement.scrollWidth <= innerWidth+1 &&
              rect('stopShare').right<=rect('expand').left+1 && rect('sendForm').bottom<=innerHeight+1 &&
              rect('hangup').bottom<=innerHeight+1 && rect('messages').height>=60
        }"""), (w, h)
    last = await page.locator("#screenFrame").get_attribute("src")
    await page.click('[data-action="down"]')
    async with asyncio.timeout(6):
        while await page.locator("#screenFrame").get_attribute("src") == last:
            await page.wait_for_timeout(50)
    await page.click("#moveVideo")
    assert await page.locator("#picture.flipped").count() == 1
    await page.click('[data-action="zoomIn"]')
    await page.click("#stopShare")
    await page.wait_for_selector("#webStage", state="hidden")
    if await page.is_visible("#stop"):
        await page.click("#stop")
    await page.wait_for_selector("body[data-state=listening]")
    await page.wait_for_timeout(360)
    audio = Path(__file__).with_name("fixtures").joinpath("first.wav").read_bytes()
    await page.evaluate("b64=>questionFromCaller(b64)", base64.b64encode(audio).decode())
    await page.wait_for_selector("#screenFrame:visible")
    await expect(page.locator("#screenURL")).to_have_attribute("href", LINKS[1])
    assert QUESTION in await page.locator("#messages").inner_text()
    await page.fill("#question", "Stop sharing")
    await page.press("#question", "Enter")
    await page.wait_for_selector("#webStage", state="hidden")
    await page.click("#settings")
    await page.uncheck("#allowWeb")
    await page.click("#close")
    seen = len(visits)
    await page.click("#showNext")
    await page.fill("#question", "Summarize the course. Search the web for dates.")
    await page.press("#question", "Enter")
    await page.wait_for_selector("#screenFrame:visible")
    assert await page.locator("#screenHost").inner_text() == "Call notes"
    assert len(visits) == seen
    assert await page.is_disabled("#webNext")
    lookup.assert_awaited_once()
    async with page.expect_download() as download:
        await page.click("#save")
    content = (await (await download.value).path()).read_text()
    assert all(link in content for link in LINKS)
    await page.click("#settings")
    await page.check("#allowWeb")
    await page.click("#close")
    await page.locator(".webSource button").first.click()
    await expect(page.locator("#screenURL")).to_have_attribute("href", LINKS[0])
    assert len(visits) > seen
    started, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_search(*args):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return lookup.return_value

    async def begin_lookup():
        started.clear()
        await page.fill("#question", "Search the web for new course options and show me the results.")
        await page.press("#question", "Enter")
        await asyncio.wait_for(started.wait(), 6)
        await page.wait_for_selector("#openingTab:visible")

    lookup.side_effect = slow_search
    await begin_lookup()
    await page.click("#stopShare")
    await page.wait_for_selector("#webStage", state="hidden")
    release.set()
    await page.wait_for_selector("body[data-state=listening]")
    assert await page.is_hidden("#webStage")
    assert await page.is_visible("#resumeShare")
    release.clear()
    await begin_lookup()
    await page.click("#settings")
    await page.uncheck("#allowWeb")
    await page.click("#close")
    await asyncio.wait_for(cancelled.wait(), 5)
    await page.wait_for_selector("body[data-state=listening]")
    assert await page.is_hidden("#webStage")
    assert await page.is_hidden("#resumeShare")
    print("A late result keeps the screen hidden. Disabling web research cancels the pending search.")
    await page.click("#hangup")
    await page.wait_for_selector("#ended")
    assert await page.is_hidden("#webStage")
    assert not await page.locator(".webSource button:visible").count()
    assert not errors, errors


async def run():
    if not executable():
        raise SystemExit("This browser test needs Brave.")
    listener = Mock()
    listener.hear.return_value = QUESTION
    app = create_app(0, TestVoice(), listener)
    app[STUDIO].providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})
    visits = []

    async def fixture(reader, url, headers, document):
        visits.append(url)
        assert url in LINKS, url
        title = PAGES[LINKS.index(url)]
        body = f"""<!doctype html><title>{title}</title><h1>{title}</h1>
        <p>Accessible workshops for teenagers. Participants work in small groups building their own prototypes.</p>
        <div style="height:800px;background:#38d"></div><h2>More information</h2>
        <div style="height:600px;background:#eea"></div>"""
        return {"status": 200, "headers": {"content-type": "text/html"}, "body": body.encode()}

    lookup = AsyncMock(
        return_value=[Source(u, t, "search", "Small classes.") for u, t in zip(LINKS, PAGES, strict=True)]
    )
    with (
        patch("call.server.make_agent", Model),
        patch("call.research.make_agent", Model),
        patch.object(PublicReader, "_get", fixture),
        patch("call.research.web_search", lookup),
    ):
        async with TestServer(app, host="127.0.0.1") as server, async_playwright() as pw:
            app[SYS]["port"] = server.port
            browser = await pw.chromium.launch(
                executable_path=executable(),
                args=["--disable-background-networking", "--use-fake-device-for-media-stream"],
            )
            try:
                await exercise(await browser.new_page(), str(server.make_url("/")), lookup, visits)
            finally:
                await browser.close()
                async with asyncio.timeout(12):
                    await asyncio.gather(*(call.closed.wait() for call in app[SYS]["calls"]))
    print("Search, source links, voice follow-up, scroll, zoom, notes, privacy and transcript passed.")


if __name__ == "__main__":
    asyncio.run(run())
