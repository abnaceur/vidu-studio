"""Standalone browser exercise with an ephemeral Studio and a second website."""

import argparse
import asyncio
import re
import secrets
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestServer
from call.admin import STUDIO
from call.direction import Line
from call.server import SYS, create_app
from call.tests.browser_admin import TestVoice
from call.workspace import Workspace
from playwright.async_api import async_playwright


class Agent:
    async def open(self):
        pass

    async def close(self):
        pass

    async def reply(self, question):
        yield Line("I heard your message.")


async def run(screens):
    password = secrets.token_urlsafe(16)
    work = Workspace()
    work.provision("admin@example.test", password)
    app = create_app(0, TestVoice(), None, workspace=work, agent=Agent)
    app[STUDIO].providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})
    site = web.Application()

    async def page(_):
        return web.Response(
            text="<html><head><link rel=icon href=data:,></head><body><h1>Example website</h1>"
            + snippet
            + "</body></html>",
            content_type="text/html",
        )

    site.router.add_get("/", page)
    async with TestServer(app) as studio, TestServer(site) as other, async_playwright() as pw:
        app[SYS]["port"] = studio.port
        base = str(studio.make_url("/admin"))
        origin = str(other.make_url("/")).rstrip("/")
        browser = await pw.chromium.launch(
            executable_path=shutil.which("brave-browser") or shutil.which("chromium"),
            args=[
                "--disable-gpu",
                "--mute-audio",
                "--disable-background-networking",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        errors = []

        async def new():
            p = await browser.new_page(viewport={"width": 1340, "height": 850})
            p.set_default_timeout(40000)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on(
                "response", lambda r: print("HTTP", r.status, r.url, flush=True) if r.status >= 400 else None
            )
            p.on("console", lambda m: print(m.text[:200], flush=True) if m.type == "error" else None)
            return p

        async def snap(p, name):
            if screens:
                screens.mkdir(parents=True, exist_ok=True)
                await p.screenshot(path=screens / (name + ".png"), full_page=True)

        async def login(p, email):
            await p.goto(base)
            await p.fill("#email", email)
            await p.fill("#password", password)
            await p.click("#signIn")
            await p.wait_for_selector("#cards .card")

        admin = await new()
        active = admin
        try:
            await login(admin, "admin@example.test")
            await admin.click("#navOrgs")
            await admin.click("#newOrg")
            await admin.fill("#orgName", "Example Academy")
            await admin.click("#saveOrg")
            await admin.locator("#assignList input").last.check()
            await admin.click("#saveAccess")
            await admin.wait_for_selector("#saveAccess:disabled:not([aria-busy])")
            await admin.click("#newUser")
            await admin.fill("#userMail", "member@example.test")
            await admin.fill("#newPassword", password)
            await admin.click("#saveUser")
            await admin.wait_for_selector("#orgUsers b")
            await snap(admin, "organization")
            await admin.set_viewport_size({"width": 375, "height": 785})
            assert await admin.evaluate("document.documentElement.scrollWidth<=innerWidth")
            await snap(admin, "mobile")
            await admin.set_viewport_size({"width": 1340, "height": 850})
            print("Created organization, assigned one agent and added a user", flush=True)
            await admin.click("#viewOrg")
            await admin.wait_for_selector("#viewing:not([hidden])")
            assert await admin.locator("#viewingName").text_content() == "Example Academy"
            assert await admin.locator("#cards h2").all_text_contents() == ["Sami Body"]
            assert not await admin.locator("#cards .edit, #cards .publish, #cards .engine").count()
            assert await admin.locator("#newAgent").is_hidden()
            await snap(admin, "member-view")
            await admin.click("#exitView")
            await admin.wait_for_selector("#organizations:not([hidden])")
            assert await admin.locator("#viewing").is_hidden()
            print("Administrator previewed the organization as a member", flush=True)
            member = active = await new()
            await login(member, "member@example.test")
            assert await member.locator("#cards .card").count() == 1
            assert (
                await member.locator("#navOrgs").is_hidden()
                and await member.locator("#newAgent").is_hidden()
            )
            assert not await member.locator(".edit, .publish").count()
            await snap(member, "member")
            await member.click(".call")
            await member.click("#lobbyMic")
            await member.click("#join")
            await member.wait_for_selector("body[data-view=call]")
            await member.fill("#question", "Hello from a member")
            await member.click("#send")
            await member.locator("#messages").get_by_text("I heard your message.").wait_for()
            await member.click("#hangup")
            print("Member call and chat verified", flush=True)
            active = admin
            await admin.click("#newOrg")
            await admin.fill("#orgName", "Second Academy")
            await admin.click("#saveOrg")
            await admin.get_by_role("heading", name="Second Academy").wait_for()
            await admin.locator("#assignList input").first.check()
            await admin.click("#saveAccess")
            await admin.wait_for_selector("#saveAccess:disabled:not([aria-busy])")
            await admin.click("#newUser")
            await admin.click("#existingAccount")
            await admin.locator("#userChoices input").first.wait_for()
            assert await admin.locator("#userChoices input").count() == 2
            await admin.fill("#findUser", "member@")
            await admin.locator("#userChoices input").check()
            assert await admin.locator("#newPassword").is_hidden()
            await snap(admin, "existing-user")
            await admin.click("#saveUser")
            await admin.wait_for_selector("#orgUsers b")
            await admin.click("#newUser")
            await admin.click("#existingAccount")
            await admin.locator("#userChoices input").first.wait_for()
            assert await admin.locator("#userChoices input").count() == 1
            await admin.keyboard.press("Escape")
            active = member
            await member.goto(base)
            await member.wait_for_selector("#teamFilter")
            assert await member.locator("#cards .card").count() == 2
            await member.select_option("#teamFilter", label="Second Academy")
            assert await member.locator("#cards h2").all_text_contents() == ["Sami Face"]
            await member.select_option("#teamFilter", label="Example Academy")
            assert await member.locator("#cards h2").all_text_contents() == ["Sami Body"]
            active = admin
            await admin.locator("#orgUsers .destructive").click()
            await admin.click("#confirmAction")
            await admin.wait_for_selector("#orgUsers p")
            await member.reload()
            await member.wait_for_selector("#cards .card")
            assert await member.locator("#cards h2").all_text_contents() == ["Sami Body"]
            print("Existing account, organization filters and independent removal verified", flush=True)
            await admin.click("#navAgents")
            await admin.locator(".publish").first.click()
            await admin.fill("#origins", origin)
            await admin.click("#saveCdn")
            await admin.wait_for_selector("#snippet")
            snippet = await admin.input_value("#snippet")
            await snap(admin, "embedding")
            visitor = active = await new()
            await visitor.goto(origin)
            frame = visitor.frame_locator("iframe")
            await frame.locator("#launcher").wait_for()
            await snap(visitor, "button")
            await frame.locator("#launcher").click()
            await frame.locator("body[data-view=call]").wait_for()
            # A virtual microphone can go straight into active speech capture.
            await (
                frame.locator("#status")
                .filter(has_text=re.compile(r"^(Listening|Hearing you…)$"))
                .wait_for()
            )
            await frame.locator("#mic").click()
            print("Embedded microphone opened", flush=True)
            await frame.locator("#question").fill("Hello from the website")
            await frame.locator("#send").click()
            await frame.locator("#messages").get_by_text("I heard your message.").wait_for()
            await snap(visitor, "widget")
            await visitor.set_viewport_size({"width": 375, "height": 740})
            await snap(visitor, "small-widget")
            await frame.locator("#hangup").click()
            await frame.locator("#launcher").wait_for()
            print("External website call, chat and hang-up verified", flush=True)
            await frame.locator("#launcher").click()
            await frame.locator("body[data-view=call]").wait_for()
            await admin.click("#disableCdn")
            await admin.click("#confirmAction")
            await frame.locator("body[data-view=ended]").wait_for()
            print("Revocation disconnected the open website call", flush=True)
            assert not errors, errors
        except Exception:
            print("Page errors", errors, flush=True)
            await snap(active, "failure")
            raise
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screens", type=Path)
    asyncio.run(run(parser.parse_args().screens))
