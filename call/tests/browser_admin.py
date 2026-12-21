"""Exercise Agent Studio against an isolated workspace, with optional real CLI turns."""

import argparse
import asyncio
import contextlib
import json
import secrets
import shutil
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestServer
from call.admin import STUDIO
from call.direction import Line
from call.server import SYS, create_app
from call.voice import MEDIA, RATE, Speech, Voice
from call.workspace import Workspace
from playwright.async_api import async_playwright, expect


class TestVoice:
    def __init__(self):
        self.face = json.loads((MEDIA / "motion.json").read_text())["intro"]
        self.body = json.loads((MEDIA / "body/motion.json").read_text())["performance"]["closed"]

    def prepare(self):
        pass

    def release(self):
        pass

    def say(self, text, *, focus, expression, avatar="face"):
        with wave.open(str(MEDIA / "welcome.wav"), "rb") as reader:
            pcm = reader.readframes(2 * RATE)
        frames = [self.body] * 48 if avatar == "body" else self.face[:48]
        return Speech(pcm, frames, [0.25, 0.5, 0.9])


class LocalModel:
    def __init__(self, provider, prompt):
        self.provider = provider
        self.prompt = prompt

    async def open(self):
        pass

    async def close(self):
        pass

    async def structured(self, question, schema):
        assert self.provider == "claude" and "cedar" in question and "Reed" in question
        return dict(
            role="Library guide",
            definition="Help library visitors find the return box.",
            greeting="Hi, I’m Reed. How can I help with your library visit?",
        )

    async def reply(self, text):
        word = "cedar" if self.provider == "claude" else "violet"
        assert word in self.prompt
        yield Line(f"Please place your books in the {word} box.", "nod", "smile", word)


async def exercise(page, base, screenshots, password):
    page.set_default_timeout(14000)
    page.on("dialog", lambda dialog: asyncio.create_task(dialog.dismiss()))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None)

    async def snap(label):
        if screenshots:
            await page.screenshot(path=screenshots / (label + ".png"), full_page=True)

    async def responsive(label):
        for width, height in ((320, 640), (390, 844), (768, 1024), (1366, 768), (1440, 900)):
            await page.set_viewport_size(dict(width=width, height=height))
            await page.evaluate("document.fonts.ready")
            await page.evaluate("""async()=>{await Promise.all([...document.images]
              .filter(i=>i.src && i.offsetWidth).map(i=>i.decode()))}""")
            await page.wait_for_timeout(100)
            layout = await page.evaluate(
                """()=>[document.body.scrollWidth,document.documentElement.scrollWidth]"""
            )
            assert max(layout) <= width + 1, (label, width, layout)
            if width in (320, 768, 1366):
                await snap(label + "-" + str(width))

    async def go_call(avatar, provider, word):
        await page.locator(".call").last.click()
        await page.wait_for_selector(f"body[data-avatar={avatar}] #join:enabled")
        assert await page.locator("#agentName").text_content() == "Reed"
        assert await page.locator("#creditProvider").text_content() == provider
        await page.click("#lobbyMic")
        await page.click("#join")
        await page.wait_for_selector("#speaker.show[data-turn=answer]", timeout=30000)
        greeting = await page.locator(".assistant p").first.text_content()
        assert "Reed" in greeting and "Sami" not in greeting, greeting
        await page.wait_for_selector("body[data-state=listening]", timeout=25000)
        await page.fill("#question", "Where do I return my library books? Name the box.")
        await page.press("#question", "Enter")
        await page.wait_for_selector("#speaker.show[data-turn=answer]", timeout=78000)
        await page.wait_for_timeout(650)
        answer = await page.locator(".assistant p").last.text_content()
        print(provider, avatar, "response", answer, flush=True)
        assert word in answer.lower(), answer
        assert await page.locator("#speaker").get_attribute("data-motion")
        await snap("call-" + avatar)
        if avatar == "body":
            assert await page.locator("#body").count() == 1
        else:
            assert await page.locator("#body").count() == 0
        await page.click("#hangup")
        await page.wait_for_selector("#ended")
        await page.click("#back")
        await page.click("#studioLink")
        await page.wait_for_selector("#agents")

    await page.goto(base + "/admin")
    await page.wait_for_selector("#signIn")
    await responsive("login")
    await page.click("#showFace")
    assert await page.locator("#showFace").get_attribute("aria-pressed") == "true"
    await page.click("#showBody")
    await page.fill("#email", "admin@example.test")
    await page.fill("#password", password)
    await page.click("#reveal")
    assert await page.locator("#password").get_attribute("type") == "text"
    await page.click("#reveal")
    await page.click("#signIn")
    await page.wait_for_selector(".card")
    assert not await page.evaluate("document.cookie.includes('sami_session')")
    assert await page.locator(".card h2").all_text_contents() == ["Sami Face", "Sami Body"]
    await responsive("agents")
    await page.click("#navSettings")
    await page.get_by_role("button", name="Connect Claude", exact=True).click()
    await page.get_by_role("button", name="Disconnect Claude", exact=True).wait_for()
    await page.select_option("#setup", "claude")
    await page.click("#saveSettings")
    await expect(page.locator("#toast span")).to_have_text("Default providers saved")
    await responsive("settings")
    await page.reload()
    await page.wait_for_selector("#setup")
    assert await page.input_value("#setup") == "claude"
    assert await page.input_value("#conversation") == "codex"
    await page.click("#navAgents")
    await page.click("#newAgent")
    await page.wait_for_selector("#editor")
    await responsive("new")
    await page.fill("#name", "Reed")
    await page.fill("#sources", "https://guide.example.org/public")
    await expect(page.locator("#ownPortrait")).to_be_hidden()
    await page.locator(".views label:has(input[value=body])").click()
    await page.select_option("#provider", "claude")
    await page.set_input_files(
        "#file",
        [
            {
                "name": "facts.md",
                "mimeType": "text/markdown",
                "buffer": b"Return library books in the cedar box.",
            },
            {"name": "times.txt", "mimeType": "text/plain", "buffer": b"We open at nine."},
        ],
    )
    await expect(page.locator("#knowledge")).to_have_value(
        "Return library books in the cedar box.\n\nWe open at nine."
    )
    await page.click("#navAgents")
    await page.wait_for_selector("dialog#confirm[open]")
    await page.click('#confirm [value="no"]')
    await page.wait_for_selector("#editor")
    assert await page.input_value("#name") == "Reed"
    await page.click("#draftButton")
    await expect(page.locator("#draftTitle")).to_have_text("Draft with Claude")
    await page.fill(
        "#brief", "Help readers return books to our library. Introduce yourself as Reed in the greeting."
    )
    await page.click("#generate")
    await page.wait_for_selector("#review", timeout=78000)
    await snap("draft")
    assert not await page.input_value("#definition")
    await page.click("#apply")
    assert len(await page.input_value("#definition")) > 15
    assert "cedar" in await page.input_value("#knowledge")
    await page.click("#save")
    await expect(page.locator(".card h2")).to_have_count(3)
    await page.reload()
    await expect(page.locator(".card h2")).to_have_text(["Sami Face", "Sami Body", "Reed"])
    print("Admin, provider connection, import, draft, creation and reload passed", flush=True)
    await snap("three")
    await go_call("body", "Claude", "cedar")
    await page.locator(".edit").last.click()
    await page.wait_for_selector("#editor")
    await expect(page.locator("#sources")).to_have_value("https://guide.example.org/public")
    await page.locator(".views label:has(input[value=face])").click()
    await page.select_option("#provider", "default")
    await page.fill("#knowledge", "Return all books in the violet box.")
    await page.fill("#greeting", "Welcome to the library. I'm Reed. How can I help?")
    await page.fill(
        "#definition", "Help visitors with book returns using only facts from this library's knowledge base."
    )
    await page.click("#save")
    await page.wait_for_selector("#agents")
    await go_call("face", "Codex", "violet")
    await page.set_viewport_size(dict(width=390, height=844))
    await page.locator(".edit").last.click()
    await page.click("#delete")
    await page.click("#confirmAction")
    await expect(page.locator(".card")).to_have_count(2)
    await page.click("#navSettings")
    await page.get_by_role("button", name="Disconnect Claude", exact=True).click()
    await page.click("#confirmAction")
    await page.get_by_role("button", name="Connect Claude", exact=True).wait_for()
    await page.click("#logout")
    await page.wait_for_selector("#signIn")
    await page.reload()
    await page.wait_for_selector("#signIn")
    assert not errors, errors
    print("Agent edits, both renderers, provider choice, deletion and logout passed", flush=True)


async def run(real, screenshots):
    if screenshots:
        screenshots.mkdir(parents=True, exist_ok=True)
    work = Workspace()
    password = secrets.token_urlsafe(24)
    work.provision("admin@example.test", password)
    app = create_app(0, Voice() if real else TestVoice(), None, workspace=work)
    with contextlib.ExitStack() as stack:
        if not real:
            app[STUDIO].providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})
            stack.enter_context(patch("call.providers.make_agent", LocalModel))
            stack.enter_context(patch("call.server.make_agent", LocalModel))
        async with TestServer(app, host="127.0.0.1") as server, async_playwright() as pw:
            app[SYS]["port"] = server.port
            browser = await pw.chromium.launch(
                executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
                args=["--disable-background-networking", "--use-fake-device-for-media-stream"],
            )
            page = await browser.new_page()
            try:
                await exercise(page, str(server.make_url("/")).rstrip("/"), screenshots, password)
            except Exception:
                for selector in (".error:visible", "#notice:visible"):
                    for note in await page.locator(selector).all_inner_texts():
                        print(note, flush=True)
                if screenshots:
                    await page.screenshot(path=screenshots / "error.png", full_page=True)
                raise
            finally:
                await browser.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--real", action="store_true", help="Use local speech and both signed-in CLIs.")
    args.add_argument("--screens", type=Path)
    options = args.parse_args()
    asyncio.run(run(options.real, options.screens))
