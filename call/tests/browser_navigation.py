"""Exercise an actual Brave tab with local test pages, simulated speech and an offline provider."""

import argparse
import asyncio
import base64
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlsplit

from aiohttp.test_utils import TestServer
from call.admin import STUDIO
from call.brave import executable
from call.direction import Line
from call.navigator import STEP_SCHEMA
from call.public_web import PublicReader
from call.research import Source
from call.server import SYS, create_app
from call.tests.record_call import BRIDGE
from call.tests.test_call import SimulatedVoice
from playwright.async_api import async_playwright, expect

SITE = "https://catalog.example.org/"
LAYOUT = """<!doctype html><meta charset=utf-8><title>Field guide</title>
<style>
body {margin:60px;background:#fcf8eb;color:#253d37;font:22px system-ui}
a,button,input,select{font:18px system-ui;color:#253d37;padding:14px;border-radius:8px;border:1px solid #c5c4b9}
button,a{background:#285348;color:white;cursor:pointer} p{max-width:560px}
h1{font:52px Georgia,serif;margin:10px 0}main{height:1600px}
</style><main>FIELD GUIDE / LIBRARY<h1>Explore the collection</h1>
<p>Browse the library by region, read a field report or try a search.</p>"""
START = """<form action=/results>
<input id=query name=q type=search aria-label="Search" placeholder="Search the library">
<button>Look up</button></form>
<p><select id=region aria-label="Region"><option>All regions</option><option>Europe</option><option>Asia</option></select>
<a id=topics href="/jump" target="_blank">Topics</a>
<button id=count onclick="this.innerText='Count '+(++window.total)">Count 0</button></p>
<p><button id=erase onclick="this.innerText='Removed'">Delete entry</button></p>
<form action=/save method=post><input type=hidden name=choice value=sample>
<button id=continue>Continue</button></form>
<button onclick="document.querySelector('dialog').showModal()">Details</button>
<dialog style="height:340px;width:480px;overflow:auto">
<p>Experience in the field</p><div style="height:680px"></div>
<h2>Experience</h2><p>Research on desert wildlife.</p><div style="height:490px"></div>
</dialog>
<aside style="position:fixed;left:-400px;top:10px"><a href="/hidden">Offscreen item</a></aside>
<script>window.total=0</script>"""


class Model:
    turns = []

    def __init__(self, *args):
        pass

    async def open(self):
        pass

    async def close(self):
        pass

    async def structured(self, data, schema):
        assert schema == STEP_SCHEMA, schema
        page = json.loads(data)
        assert "knowledgeBase" not in page and "profile" not in page
        assert all(c["name"] != "Offscreen item" for c in page["controls"])
        name = "Topics" if not page["completed"] else "Field reports"
        key = next(c["id"] for c in page["controls"] if c["name"] == name)
        return dict(op="click", target=key, value="", last=bool(page["completed"]))

    async def reply(self, turn):
        self.turns.append(turn)
        yield Line("Here is the requested page.")


async def exercise(page, base, service, listener, visits, screenshots):
    errors = []
    events = []
    page.set_default_timeout(16000)
    page.on("pageerror", lambda err: errors.append(str(err)))

    def observe(raw):
        packet = json.loads(raw)
        if packet["type"] in ("error", "fatal"):
            errors.append(packet["message"])
        events.append(packet["type"])

    page.on("websocket", lambda ws: ws.on("framereceived", observe))
    await page.add_init_script(BRIDGE)
    await page.goto(base)
    await page.click("#join")
    await page.wait_for_selector("#speaker.show")
    await page.click("#stop")
    await page.wait_for_selector("body[data-state=listening]")
    session = next(iter(service["calls"]))
    screen = session.research.screen

    async def shot(name):
        if screenshots:
            await page.screenshot(path=screenshots / f"{name}.jpg", quality=90)

    async def ask(text, voice=False):
        if voice:
            await page.wait_for_timeout(430)
            listener.hear.return_value = text
            audio = Path(__file__).with_name("fixtures").joinpath("first.wav").read_bytes()
            await page.evaluate("audio=>questionFromCaller(audio)", base64.b64encode(audio).decode())
            await page.wait_for_selector("body[data-state=recording]")
        else:
            await page.fill("#question", text)
            await page.press("#question", "Enter")
        await expect(page.locator(".user p").last).to_have_text(text)
        await page.wait_for_selector("body[data-state=listening]")
        assert not errors, errors

    async def ready():
        await page.wait_for_selector("#screenFrame:visible")
        await page.evaluate("document.getElementById('screenFrame').decode()")

    async def tap(selector):
        await ready()
        if session.research.manual:
            await asyncio.wait_for(asyncio.shield(session.research.manual), 8)
        await page.wait_for_timeout(180)
        target = await screen.active.page.locator(selector).bounding_box()
        viewport = screen.active.page.viewport_size
        box = await page.locator("#screenFrame").bounding_box()
        scale = min(box["width"] / viewport["width"], box["height"] / viewport["height"])
        coords = [
            box[k] + (box[size] - viewport[size] * scale) / 2 + (target[k] + target[size] / 2) * scale
            for k, size in [("x", "width"), ("y", "height")]
        ]
        await page.mouse.click(*coords)

    await ask("Share your screen.", voice=True)
    await ready()
    assert screen.page.kind == "home" and not visits
    await shot("home")
    await page.click("#tabTools")
    await page.fill("#browserText", SITE)
    await page.click("#applyAction")
    await expect(page.locator("#screenURL")).to_have_attribute("href", SITE)
    await ready()
    tab = screen.active
    remote = tab.page
    await ask("Type Dubai in the search box.")
    await expect(remote.locator("#query")).to_have_value("Dubai")
    assert "target" in events
    await ask("Select Asia.")
    await expect(remote.locator("#region")).to_have_value("Asia")
    await ask("Scroll down.")
    paused = await remote.evaluate("scrollY")
    assert paused > 100
    await ask("Stop sharing your screen.", voice=True)
    await page.wait_for_selector("#resumeShare")
    await shot("paused")
    assert not screen.visible and not screen.pump
    events.clear()
    await remote.evaluate("document.body.style.color='#663355'")
    await page.wait_for_timeout(530)
    assert "frame" not in events
    await ask("Open screen sharing again.", voice=True)
    await ready()
    assert screen.active is tab
    assert [c["name"] for c in await tab.context.cookies(SITE)] == ["region"]
    assert await remote.evaluate("scrollY") == paused
    await expect(remote.locator("#query")).to_have_value("Dubai")
    await expect(remote.locator("#region")).to_have_value("Asia")
    await ask("Scroll to the top.")
    print("Spoken start, stop and resume preserve the same form and scroll position.")
    for counter, (w, h) in enumerate([(320, 640), (390, 844), (768, 1024), (932, 430), (1366, 768)], 1):
        await page.set_viewport_size(dict(width=w, height=h))
        await tap("#count")
        await expect(remote.locator("#count")).to_have_text(f"Count {counter}")
        await page.wait_for_timeout(550)
        await shot(f"active-{w}")
        await page.click("#tabTools")
        await shot(f"tools-{w}")
        assert await page.evaluate("""()=>{
            const rect=id=>document.getElementById(id).getBoundingClientRect()
            return document.documentElement.scrollWidth<=innerWidth+1 &&
              rect('stopShare').right<=rect('expand').left+1 && rect('sendForm').bottom<=innerHeight+1 &&
              rect('tools').left>=0 && rect('hangup').right<=innerWidth+1 &&
              rect('shareScreen').right<=rect('hangup').left+1 && rect('messages').height>=55 &&
              rect('applyAction').right <= rect('picture').right
        }"""), (w, h)
        await page.click("#dismissSheet")
    await page.click("#expand")
    await page.wait_for_timeout(240)
    await tap("#count")
    await expect(remote.locator("#count")).to_have_text("Count 6")
    await page.click("#expand")
    await page.wait_for_timeout(240)
    await tap("#region")
    await page.select_option("#browserSelect", "Europe")
    await page.click("#applyAction")
    await expect(remote.locator("#region")).to_have_value("Europe")
    await tap("#erase")
    await page.wait_for_selector("#cancelAction")
    await shot("review")
    await page.click("#cancelAction")
    await expect(remote.locator("#erase")).to_have_text("Delete entry")
    await tap("#erase")
    await page.wait_for_selector("#cancelAction")
    await page.click("#applyAction")
    await expect(remote.locator("#erase")).to_have_text("Removed")
    await tap("#query")
    await page.fill("#browserText", "city")
    await page.click("#applyAction")
    await expect(page.locator("#screenURL")).to_have_attribute("href", SITE + "results?q=city")
    await page.wait_for_timeout(220)
    await page.click(".history [data-action=back]")
    await expect(page.locator("#screenURL")).to_have_attribute("href", SITE)
    await ask("Go forward.")
    assert screen.page.url == SITE + "results?q=city"
    await ask("Go back.")
    assert screen.page.url == SITE
    print("Pointer mapping in five sizes and fullscreen, forms, confirmation and navigation passed.")
    await ask("Click Details.")
    assert await remote.locator("dialog").is_visible()
    assert "Explore the collection" not in Model.turns[-1]["visibleTextInBrave"]
    underlying = await remote.evaluate("scrollY")
    await ask("Scroll down.")
    assert await remote.evaluate("scrollY") == underlying
    assert await remote.locator("dialog").evaluate("node=>node.scrollTop") > 100
    await ask("Highlight Experience.")
    assert await remote.evaluate("getSelection().anchorNode.parentElement.tagName") == "H2"
    await ask("Press Escape.")
    assert await remote.locator("dialog").is_hidden()
    await ask("Scroll to the top.")
    print("A modal receives scrolling, highlighting and keyboard input independently.")
    await tap("#continue")
    await page.wait_for_selector("#cancelAction")
    await page.click("#cancelAction")
    await asyncio.wait_for(asyncio.shield(session.research.manual), 5)
    assert remote.url == SITE and SITE + "save" not in visits
    await tap("#continue")
    await page.wait_for_selector("#cancelAction")
    await page.click("#stopShare")
    await page.click("#resumeShare")
    await ready()
    assert remote.url == SITE and SITE + "save" not in visits
    # A caller who takes more than three seconds must still get an accurate result.
    task = asyncio.create_task(ask("Click Continue."))
    await page.wait_for_selector("#cancelAction")
    await page.wait_for_timeout(3210)
    assert SITE + "save" not in visits and not task.done()
    await page.click("#applyAction")
    await task
    assert visits.count(SITE + "save") == 1
    assert "Sample received" in Model.turns[-1]["visibleTextInBrave"]
    assert not Model.turns[-1]["limitations"]
    await ask("Go back.")
    print("Declined and interrupted forms stay intact. Delayed approval submits exactly once.")
    await ask("Explore the menus and open the report about desert wildlife.")
    assert screen.page.url == SITE + "reports", screen.page
    assert len(Model.turns[-1]["browserActions"]) == 2
    assert "Desert wildlife" in Model.turns[-1]["visibleTextInBrave"]
    assert SITE + "jump" in visits
    await ask("Go back.")
    assert screen.page.url == SITE + "topics"
    await ask("Go back.")
    assert screen.page.url == SITE
    await ask("Go forward.")
    await ask("Go forward.")
    assert screen.page.url == SITE + "reports"
    await ask("Highlight Desert wildlife.")
    assert await remote.evaluate("getSelection().toString()") == "Desert wildlife"
    print("Slow links and redirects preserve usable history, heading selected.")
    await page.click("#stopShare")
    await page.click("#resumeShare")
    await ready()
    assert screen.page.url == SITE + "reports"
    await page.click("#tabTools")
    await page.click("#closeTab")
    await page.wait_for_selector("#webStage", state="hidden")
    if not remote.is_closed():
        await remote.wait_for_event("close", timeout=3000)
    assert not screen.active and not await page.is_visible("#resumeShare")
    await page.click("#shareScreen")
    await ready()
    assert screen.active is not tab
    assert not await screen.active.context.cookies(SITE)
    await ask("Close the browser tab.")
    assert not screen.active
    await ask("Open " + SITE)
    await ask("Search this site for birds.")
    assert screen.page.url == SITE + "reports", screen.page
    assert Model.turns[-1]["publicSearch"] == "Results provided"
    assert "unavailable" in Model.turns[-1]["limitations"]
    print("Blocked search used the provider with the original site restriction.")
    await page.click("#hangup")
    await page.wait_for_selector("#ended:visible")
    assert not errors, errors
    print("Multi-step navigation, tab disposal, clean restart and hang-up passed.")


async def run(screenshots=None):
    if screenshots:
        screenshots.mkdir(exist_ok=True, parents=True)
    visits = []

    async def fixture(reader, url, headers, document, *, method="GET", body=None):
        assert url.startswith(SITE)
        if url == SITE + "save":
            assert method == "POST" and body == b"choice=sample"
        else:
            assert method == "GET"
        visits.append(url)
        if url == SITE + "results?q=city":
            assert headers.get("Cookie") == "region=eu", "Preference was lost on search"
        if url == SITE + "results?q=birds":
            return {"status": 403, "body": b"Unavailable"}
        if url == SITE + "jump":
            return SITE + "topics"
        if url == SITE + "reports":
            await asyncio.sleep(3.1)
        body = (
            LAYOUT
            + {
                "/": START,
                "/save": "<h2>Sample received</h2>",
                "/results": "<h2>Search results for city</h2><a href='/topics'>Topics</a>",
                "/topics": "<h2>Topics</h2><a href='/reports'>Field reports</a>",
                "/reports": "<h2>Desert wildlife</h2><p>Cameras captured a rare sighting on the dunes.</p>",
            }[urlsplit(url).path]
            + "</main>"
        )
        response = {"content-type": "text/html"}
        if url == SITE:
            response["set-cookie"] = "region=eu; Path=/; Secure; HttpOnly; SameSite=Lax"
        return {"status": 200, "headers": response, "body": body.encode()}

    listener = Mock()
    app = create_app(0, SimulatedVoice(), listener)
    app[STUDIO].providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})

    async def lookup(provider, query, links):
        assert query == "site:catalog.example.org birds", query
        return [Source(SITE + "reports", "Birds", "search", "Birds live in the desert.")]

    with (
        patch("call.server.make_agent", Model),
        patch("call.navigator.make_agent", Model),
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
            page = await browser.new_page(viewport={"width": 1366, "height": 768})
            try:
                await exercise(page, str(server.make_url("/")), app[SYS], listener, visits, screenshots)
            except Exception:
                if screenshots:
                    await page.screenshot(path=screenshots / "failed.jpg")
                raise
            finally:
                await browser.close()
                async with asyncio.timeout(12):
                    await asyncio.gather(*(c.closed.wait() for c in app[SYS]["calls"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--screens", type=Path)
    asyncio.run(run(cli.parse_args().screens))
