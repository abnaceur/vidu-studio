import asyncio
import base64
import io
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp import ClientSession, CookieJar
from aiohttp.test_utils import TestServer
from call import portraits
from call.admin import STUDIO
from call.creator import Creator, decode_upload, prompt, square
from call.profiles import Invalid
from call.server import SYS, create_app
from call.tests.test_admin import Voice
from call.workspace import Workspace
from PIL import Image


def data_url(size=(800, 600), kind="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", size, (120, 90, 60)).save(buffer, format=kind)
    mime = {"PNG": "png", "JPEG": "jpeg"}[kind]
    return f"data:image/{mime};base64," + base64.b64encode(buffer.getvalue()).decode()


async def fake_compile(self, agent, frames, bundle, box):
    for name in portraits.ASSETS:
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}" if name.endswith(".json") else b"asset")
    (bundle / "motion.json").write_text(json.dumps({"clips": [{"name": n} for n in sorted(portraits.CLIPS)]}))


class Inputs(unittest.TestCase):
    def test_uploads_and_prompt(self):
        self.assertEqual(decode_upload(data_url()).size, (800, 600))
        for bad in ("hello", "data:image/png;base64,AAAA", data_url((100, 100)),
                    "data:image/gif;base64," + data_url().split(",")[1], "data:text/html;base64,PGh0bWw+"):
            with self.subTest(bad=bad[:30]), self.assertRaises(Invalid):
                decode_upload(bad)
        self.assertEqual(square(Image.new("RGB", (1600, 900))).size, (1254, 1254))
        with self.assertRaises(Invalid):
            prompt("", False)
        self.assertIn("likeness reference", prompt("", True))
        self.assertIn("navy blazer", prompt("navy blazer", False))


class Pipeline(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.work = Workspace(str(Path(self.folder.name) / "workspace.sqlite3"))
        self.creator = Creator(self.work, Voice())
        self.creator.readiness = lambda: []
        self.creator.generate = AsyncMock(return_value=Image.new("RGB", (1254, 1254), (200, 180, 160)))
        self.creator.fit = AsyncMock(return_value=[186, -58, 1058, 814])

    async def asyncTearDown(self):
        await self.creator.close()
        self.work.close()
        self.folder.cleanup()

    async def draft(self, **data):
        info = self.creator.start_draft(data or {"description": "A calm network engineer"})
        await self.creator.drafts[info["id"]]["task"]
        return self.creator.draft_info(info["id"])

    async def test_draft_then_animation_installs_the_portrait(self):
        info = await self.draft(description="", reference=data_url())
        self.assertEqual(info["state"], "ready")
        self.assertTrue(self.creator.generate.call_args.args[1].name == "reference.png")
        self.assertIn("likeness", self.creator.generate.call_args.args[0])
        with self.assertRaises(Invalid):
            self.creator.queue("sami-body", "missing")
        profile = self.work.save(dict(avatar="face", name="Nova", role="Network engineer",
                                      definition="Keep the network healthy."))
        with (
            patch.object(Creator, "render", AsyncMock()),
            patch.object(Creator, "compile", fake_compile),
            patch("call.tools.prepare_speech_poses.prepare") as prepare,
        ):
            self.creator.queue(profile.id, info["id"])
            self.assertEqual(self.creator.job(profile.id)["stage"], "queued")
            await self.creator.worker
        job = self.creator.job(profile.id)
        self.assertEqual((job["stage"], job["percent"]), ("done", 100))
        prepare.assert_called_once()
        saved = self.work.profile(profile.id)
        self.assertEqual((saved.avatar, saved.version), ("portrait", 2))
        self.assertEqual(saved.greeting, "Hi, I’m Nova. How can I help?")
        folder = portraits.folder(self.work.portraits, profile.id)
        portraits.verify_bundle(folder)
        card, _ = portraits.load_details(folder)
        self.assertTrue(card["agent"])
        self.assertIn("Network engineer", card["intro"])
        self.assertTrue((folder / "opening.json").is_file())
        self.assertNotIn("representative", saved.prompt(representative=False))
        self.assertEqual(self.creator.drafts, {})

    async def test_failures_are_reported_and_can_be_retried(self):
        info = await self.draft()
        profile = self.work.save(dict(avatar="body", name="Ivy", role="Ops", definition="Watch servers."))
        with patch.object(Creator, "render", AsyncMock(side_effect=Invalid("Rendering stopped unexpectedly."))):
            self.creator.queue(profile.id, info["id"])
            await self.creator.worker
        job = self.creator.job(profile.id)
        self.assertEqual((job["stage"], job["message"]), ("failed", "Rendering stopped unexpectedly."))
        self.assertEqual(self.work.profile(profile.id).avatar, "body")
        with patch.object(Creator, "render", AsyncMock()), patch.object(Creator, "compile", fake_compile), patch(
            "call.tools.prepare_speech_poses.prepare"
        ):
            self.creator.retry(profile.id)
            await self.creator.worker
        self.assertEqual(self.creator.job(profile.id)["stage"], "done")
        with self.assertRaises(Invalid):
            self.creator.retry(profile.id)

    async def test_draft_errors_and_single_generation(self):
        self.creator.fit = AsyncMock(side_effect=Invalid("The face isn't centred and facing the camera."))
        info = await self.draft()
        self.assertEqual((info["state"], info["image"]), ("failed", None))
        self.assertIn("centred", info["message"])
        slow = asyncio.Event()
        self.creator.generate = AsyncMock(side_effect=lambda *a: slow.wait())
        first = self.creator.start_draft({"description": "one"})
        with self.assertRaises(Invalid):
            self.creator.start_draft({"description": "two"})
        self.creator.drafts[first["id"]]["task"].cancel()


class CreatorAPI(unittest.IsolatedAsyncioTestCase):
    async def test_saving_requires_a_ready_portrait_and_returns_the_job(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        work = Workspace(str(Path(folder.name) / "workspace.sqlite3"))
        password = secrets.token_urlsafe(18)
        work.provision("admin@example.test", password)
        app = create_app(0, Voice(), None, workspace=work)
        studio = app[STUDIO]
        studio.creator.readiness = lambda: []
        studio.creator.generate = AsyncMock(return_value=Image.new("RGB", (1254, 1254)))
        studio.creator.fit = AsyncMock(return_value=[186, -58, 1058, 814])
        studio.creator.start = lambda: None  # Keep the job queued; the pipeline is tested above.
        async with TestServer(app, host="127.0.0.1") as server, ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
            app[SYS]["port"] = server.port
            base = str(server.make_url("/")).rstrip("/")
            headers = {"Origin": base}
            async with client.post(base + "/admin/api/login", json=dict(email="admin@example.test", password=password), headers=headers) as r:
                headers["X-CSRF-Token"] = (await r.json())["csrf"]

            async def call(method, path, body=None, status=200):
                async with client.request(method, base + "/admin/api/" + path, json=body, headers=headers) as r:
                    data = await r.read()
                    self.assertEqual(r.status, status, data[:300])
                    return json.loads(data) if r.content_type == "application/json" else data

            agent = dict(avatar="face", name="Nova", role="Ops", definition="Watch servers.")
            await call("POST", "agents", dict(agent, portraitDraft="abc"), status=400)
            draft = await call("POST", "portrait-drafts", dict(description="A calm engineer"), status=202)
            await studio.creator.drafts[draft["id"]]["task"]
            ready = await call("GET", "portrait-drafts/" + draft["id"])
            self.assertEqual(ready["state"], "ready")
            self.assertTrue((await call("GET", ready["image"].removeprefix("/admin/api/")))[:8] == b"\x89PNG\r\n\x1a\n")
            await call("POST", "agents/sami-face", dict(agent, portraitDraft=draft["id"]), status=405)
            created = await call("POST", "agents", dict(agent, portraitDraft=draft["id"]), status=201)
            self.assertEqual((created["avatar"], created["portraitJob"]["stage"]), ("face", "queued"))
            job = await call("GET", "agents/" + created["id"] + "/portrait-job")
            self.assertEqual(job["job"]["stage"], "queued")
            self.assertEqual((await call("GET", "workspace"))["portraitJobs"][created["id"]]["stage"], "queued")
            image = await call("GET", "agents/" + created["id"] + "/portrait-job.png")
            self.assertEqual(image[:4], b"\x89PNG")
            big = "data:image/png;base64," + "A" * (5 * 1024 * 1024)
            await call("POST", "portrait-drafts", dict(reference=big), status=413)
            await call("PUT", "settings", dict(setup="codex", conversation="codex", version=1, pad="x" * 300000), status=413)


if __name__ == "__main__":
    unittest.main()
