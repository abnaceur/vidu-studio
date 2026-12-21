"""Browser exercise of custom portraits and operations access, with a stubbed image generator and executor."""

import argparse
import asyncio
import secrets
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

from aiohttp.test_utils import TestServer
from call.admin import STUDIO
from call.direction import Line
from call.operations import Executor
from call.server import SYS, create_app
from call.tests.browser_admin import TestVoice
from call.workspace import Workspace
from PIL import Image
from playwright.async_api import async_playwright

KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ\n-----END OPENSSH PRIVATE KEY-----"


class Agent:
    credential = None

    async def open(self):
        self.step = 0

    async def close(self):
        pass

    async def reply(self, question):
        yield Line("I can only chat.")

    async def structured(self, question, schema):
        self.step += 1
        say = lambda text: [dict(head="steady", expression="neutral", focus="", text=text)]  # noqa: E731
        act = lambda command: dict(credential=Agent.credential, command=command, method="", path="", body="",  # noqa: E731
                                   purpose="Check nginx")
        script = {
            1: dict(lines=say("Checking nginx."), action=act("systemctl status nginx")),
            2: dict(lines=say("It is stopped. Shall I start it?"), action=act("systemctl start nginx")),
            3: dict(lines=say("Nginx is running again."), action=None),
        }
        return script[self.step]


class FakeExecutor(Executor):
    def __init__(self):
        self.commands = []

    async def run(self, credential, secret, action, known_hosts):
        self.commands.append(action["command"])
        return 0, "nginx.service - active (running)" if "status" not in action["command"] else "inactive (dead)", ""


async def run(screens):
    password = secrets.token_urlsafe(16)
    folder = Path(__import__("tempfile").mkdtemp(prefix="studio-browser-"))
    work = Workspace(str(folder / "workspace.sqlite3"))
    work.provision("admin@example.test", password)
    app = create_app(0, TestVoice(), None, workspace=work, agent=Agent)
    studio = app[STUDIO]
    studio.providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})
    studio.creator.readiness = lambda: []

    async def generate(text, reference=None):
        await asyncio.sleep(1.5)
        return Image.new("RGB", (1254, 1254), (60, 90, 140))

    studio.creator.generate = generate
    studio.creator.fit = AsyncMock(return_value=[186, -58, 1058, 814])

    async def slow_render(agent, folder_, frames, box):
        for i in range(1, 200):
            studio.creator._set(agent, "render", i / 1012, f"Rendering poses · {i} of 1012")
            await asyncio.sleep(0.5)

    studio.creator.render = slow_render
    executor = app[SYS]["executor"] = FakeExecutor()
    errors = []
    async with TestServer(app) as server, async_playwright() as pw:
        app[SYS]["port"] = server.port
        base = str(server.make_url("/admin"))
        browser = await pw.chromium.launch(
            executable_path=shutil.which("brave-browser") or shutil.which("chromium"),
            args=["--disable-gpu", "--mute-audio", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
        )
        page = await browser.new_page(viewport={"width": 1340, "height": 900})
        page.set_default_timeout(30000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "favicon" not in m.text else None)

        async def snap(name):
            if screens:
                screens.mkdir(parents=True, exist_ok=True)
                await page.screenshot(path=screens / (name + ".png"), full_page=True)

        try:
            await page.goto(base)
            await page.fill("#email", "admin@example.test")
            await page.fill("#password", password)
            await page.click("#signIn")
            await page.wait_for_selector("#cards .card")
            # 1. Custom portrait from a description and a reference photo.
            await page.click("#newAgent")
            assert await page.locator("#creator").is_hidden()
            await page.click("#customPortrait")
            await page.wait_for_selector("#creator:not([hidden])")
            photo = folder / "reference.png"
            Image.new("RGB", (900, 1200), (200, 160, 130)).save(photo)
            await page.set_input_files("#referencePhoto", str(photo))
            await page.wait_for_selector("#referenceBox:not([hidden])")
            await page.fill("#portraitDescription", "A calm network engineer in a navy jacket.")
            await page.click("#generatePortrait")
            await page.wait_for_selector("#portraitState:text('Generating')")
            await page.wait_for_selector("#portraitState:text('Portrait ready')")
            assert await page.locator("#portraitImage").evaluate("img => img.complete && img.naturalWidth === 1254")
            await snap("portrait-draft")
            await page.fill("#name", "Nova")
            await page.fill("#role", "Network engineer")
            await page.fill("#definition", "Keep the campus network healthy.")
            await page.click("#save")
            await page.wait_for_url("**#edit/*")
            await page.wait_for_selector("#portraitJob:not([hidden])")
            await page.wait_for_function("document.getElementById('jobBar').style.width !== '0%' && parseFloat(document.getElementById('jobBar').style.width) > 0")
            stage = await page.text_content("#jobStage")
            assert stage.startswith("Preparing the animation"), stage
            await snap("portrait-job")
            print("Custom portrait generated and animation progress shown:", stage, flush=True)
            await page.click("#navAgents")
            await page.wait_for_selector(".badge.preparing")
            print("Agent card shows", await page.text_content(".badge.preparing"), flush=True)
            # 2. Access for the original body agent: credential, roles and trusted organization.
            await page.goto(base + "#organizations")
            await page.click("#newOrg")
            await page.fill("#orgName", "Ops team")
            await page.click("#saveOrg")
            await page.locator("#assignList input[value='sami-body']").check()
            await page.click("#saveAccess")
            await page.wait_for_selector("#saveAccess:disabled:not([aria-busy])")
            await page.goto(base + "#edit/sami-body")
            await page.wait_for_selector("#accessBody:not([hidden])")
            await page.click("#addCredential")
            await page.fill("#credentialLabel", "Web server")
            await page.fill("#credentialHost", "10.0.0.5")
            await page.fill("#credentialUser", "deploy")
            await page.fill("#credentialSecret", KEY)
            await page.click("#saveCredential")
            await page.wait_for_selector("#credentialList .credential")
            assert "deploy@10.0.0.5" in await page.text_content("#credentialList")
            assert KEY not in await page.content()
            await page.fill("#roles", "Manage nginx. Never delete data.")
            await page.locator("#trustList input").check()
            await page.click("#saveRoles")
            await page.wait_for_selector("#saveRoles:disabled:not([aria-busy])")
            await page.reload()
            await page.wait_for_selector("#accessBody:not([hidden])")
            assert await page.input_value("#roles") == "Manage nginx. Never delete data."
            assert await page.locator("#trustList input").is_checked()
            await snap("access")
            print("Credential added, roles and trusted organization saved", flush=True)
            Agent.credential = work.vault.credentials("sami-body")[0]["id"]
            # 3. A call: the read runs at once, the change waits for Approve.
            await page.goto(str(server.make_url("/call/sami-body")))
            await page.click("#lobbyMic")
            await page.click("#join")
            await page.wait_for_selector("body[data-view=call]")
            await page.fill("#question", "Is nginx running?")
            await page.click("#send")
            await page.wait_for_selector(".actionCard.approval .labActions button:last-child")
            assert executor.commands == ["systemctl status nginx"], executor.commands
            assert "inactive (dead)" in await page.locator(".actionCard.succeeded pre").last.text_content()
            assert "systemctl start nginx" in await page.text_content(".actionCard.approval pre.command")
            await snap("approval")
            await page.click(".actionCard.approval .labActions button:last-child")
            await page.locator("#messages").get_by_text("Nginx is running again.").wait_for()
            assert executor.commands == ["systemctl status nginx", "systemctl start nginx"], executor.commands
            await snap("approved")
            print("Read-only check ran; change ran only after Approve", flush=True)
            modes = [entry["mode"] for entry in work.vault.log("sami-body")]
            assert modes == ["approved", "read"], modes
            assert not errors, errors
        except Exception:
            print("Page errors", errors, flush=True)
            await snap("failure")
            raise
        finally:
            await browser.close()
            await studio.creator.close()
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screens", type=Path)
    asyncio.run(run(parser.parse_args().screens))
