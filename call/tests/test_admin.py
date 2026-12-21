"""Local administrator API, session, profile isolation and per-call routing checks."""

import dataclasses
import json
import secrets
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from aiohttp import ClientSession, CookieJar, WSServerHandshakeError
from aiohttp.test_utils import TestServer
from call import labs, portraits
from call.admin import STUDIO
from call.direction import Line
from call.profiles import Conflict, Invalid
from call.server import SYS, create_app
from call.voice import Speech
from call.workspace import Workspace, verify_password

FIXTURE = {
    "name": "Reed",
    "avatar": "body",
    "role": "Library guide",
    "definition": "Answer visitors in one sentence about library services.",
    "knowledge": "Books go in the cedar box.",
    "greeting": "Hello! I’m Reed, the library guide.",
}


def portrait_fixture(work, root):
    work.portraits = Path(root)
    folder = work.portraits / "reed"
    (folder / "face").mkdir(parents=True)
    for name in portraits.ASSETS:
        (folder / name).write_bytes(b"example portrait data")
    (folder / "motion.json").write_text(json.dumps({"clips": [{"name": n} for n in sorted(portraits.CLIPS)]}))
    card = {
        "email": "reed@example.test",
        "website": "https://example.test",
        "linkedin": "https://www.linkedin.com/in/example",
        "github": "https://github.com/example",
        "intro": "This is a demonstration.",
        "topics": {"Hiring": "Tell me about the library."},
        "extra": "Do not expose extra fields.",
    }
    details = {"card": card, "pronunciation": {"Reed": "Read"}}
    (folder / "details.json").write_text(json.dumps(details))
    return folder


def sampled_voice(folder, value=1):
    np.savez(
        folder / "voice.npz",
        tokens=np.full((1, 100), value, dtype=np.int64),
        features=np.full((1, 200, 80), value, dtype=np.float32),
        speaker=np.full((1, 192), value, dtype=np.float32),
    )
    return portraits.load_voice(folder, {"modeledVoice": True})


class Persistence(unittest.TestCase):
    def test_migrate_members_and_preserve_account_on_org_deletion(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "studio.sqlite3"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE organizations(id TEXT PRIMARY KEY,name TEXT UNIQUE, version INTEGER);
                INSERT INTO organizations VALUES('first','First',1);
                CREATE TABLE members(id TEXT PRIMARY KEY,org TEXT REFERENCES organizations ON DELETE CASCADE,
                    email TEXT UNIQUE, salt BLOB, digest BLOB);
                INSERT INTO members VALUES('person','first','test@example.test',X'0102',X'0304');
            """)
            db.close()
            for _ in range(2):
                store = Workspace(path)
                directory = store.directory
                self.assertEqual(
                    tuple(directory.member("test@example.test")),
                    ("test@example.test", b"\x01\x02", b"\x03\x04", "person"),
                )
                self.assertEqual([t["name"] for t in directory.teams("person")], ["First"])
                store.close()
            store = Workspace(path)
            self.addCleanup(store.close)
            directory = store.directory
            org = directory.save(dict(name="Other", agents=["sami-body"]))
            directory.assign_user(org, "person")
            directory.remove("first", 1)
            self.assertTrue(directory.assigned("person", "sami-body"))
            self.assertEqual(len(directory.users()), 1)
            self.assertFalse(store.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_a_change_of_speaker_invalidates_the_cached_greeting(self):
        with tempfile.TemporaryDirectory() as directory:
            root, voice = Path(directory), Voice()
            first = sampled_voice(root)
            second = sampled_voice(root, 2)
            for ref in (None, first, first, second, second, None):
                portraits.opening(root, voice, "Welcome.", reference=ref)
            self.assertEqual(voice.references, [None, first, second, None])
            self.assertNotIn(second.signature, (root / "opening.json").read_text())

    def test_missing_or_invalid_voice_cannot_silently_switch_to_a_different_speaker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(portraits.load_voice(root, {}))
            for bad in (None, b"unreadable", b"x" * 256001):
                if bad:
                    (root / "voice.npz").write_bytes(bad)
                with self.assertRaises(Invalid):
                    portraits.load_voice(root, {"modeledVoice": True})
            with self.assertRaises(Invalid):
                sampled_voice(root, -1)

    def test_prepared_introduction_invalidates_when_the_spoken_text_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root, voice = Path(directory), Voice()
            first = portraits.opening(root, voice, "I’m Reed’s AI representative.")
            self.assertEqual(first, portraits.opening(root, voice, "I’m Reed’s AI representative."))
            self.assertEqual(len(voice.log), 1)
            portraits.opening(root, voice, "I’m Reed’s AI assistant.")
            self.assertEqual(len(voice.log), 2)
            (root / "opening.json").write_text("bad data")
            self.assertEqual(first, portraits.opening(root, voice, "I’m Reed’s AI assistant."))
            self.assertEqual(len(voice.log), 3)

    def test_only_fixed_tab_phrases_can_be_prepared_and_each_voice_is_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root, voice = Path(directory), Voice()
            phrase = "I’m sharing the Brave tab."
            first = sampled_voice(root)
            second = sampled_voice(root, 2)
            for ref in (first, first, second, second):
                portraits.tab_phrase(root, voice, phrase, reference=ref)
            self.assertEqual(voice.references, [first, second])
            with self.assertRaises(KeyError):
                portraits.tab_phrase(root, voice, "A caller's arbitrary request")
            self.assertFalse((root / "opening.json").exists())
            self.assertFalse(set(portraits.TAB_PHRASES.values()) & portraits.ASSETS)

    def test_portrait_install_and_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "workspace.sqlite3"
            work = Workspace(database)
            self.addCleanup(work.close)
            folder = portrait_fixture(work, work.portraits)
            for identifier in ("../reed", "reed/private", "sami-face"):
                with self.assertRaises(Invalid):
                    work.install_portrait(identifier, FIXTURE)
            with self.assertRaises(Invalid):
                work.save(dict(FIXTURE, avatar="portrait"))
            avatar = work.install_portrait("reed", dict(FIXTURE, greeting=""))
            self.assertIn("AI representative", avatar.welcome)
            self.assertIn("third person", avatar.prompt())
            self.assertIn("on-screen face", avatar.prompt())
            self.assertNotIn("cedar box", work.profile("sami-face").prompt())
            self.assertNotIn("AI representative", work.profile("sami-body").prompt())
            with self.assertRaises(Conflict):
                work.install_portrait("reed", FIXTURE)
            with self.assertRaises(Invalid):
                work.save({**avatar.admin(), "avatar": "body"}, avatar.id)
            updated = work.save({**avatar.admin(), "role": "Director"}, avatar.id)
            reopened = Workspace(database)
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.profile("reed"), updated)
            self.assertEqual(reopened.portraits / "reed", folder)
            work.delete("reed", updated.admin())
            (folder / "face/nod-smile.webp").unlink()
            with self.assertRaises(Invalid):
                work.install_portrait("reed", FIXTURE)
            self.assertIsNone(work.profile("reed"))

    def test_card_checks_and_spoken_names(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Workspace()
            self.addCleanup(work.close)
            folder = portrait_fixture(work, directory)
            card, spelling = portraits.load_details(folder)
            self.assertNotIn("extra", card)
            self.assertEqual(portraits.pronounce("REED’s freedom", spelling), "Read’s freedom")
            card["website"] = "javascript:void(0)"
            (folder / "details.json").write_text(json.dumps({"card": card}))
            with self.assertRaises(Invalid):
                work.install_portrait("reed", FIXTURE)

    def test_provisioning_and_profile_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "workspace.sqlite3"
            work = Workspace(database)
            password = secrets.token_urlsafe(24)
            work.provision("me@example.test", password)
            with self.assertRaises(Invalid):
                work.provision("me@example.test", password)
            account = work.account()
            self.assertTrue(verify_password(account, " ME@EXAMPLE.TEST ", password))
            self.assertFalse(verify_password(account, "notme@example.test", password))
            work.connect("claude", True)
            work.set_preferences({"setup": "claude", "conversation": "codex", "version": 1})
            original = work.profile("sami-face")
            work.save({**original.admin(), "knowledge": "This agent knows the red planet."}, original.id)
            with self.assertRaises(Conflict):
                work.save(original.admin(), original.id)
            custom = work.save(FIXTURE)
            work.close()
            self.assertNotIn(password.encode(), database.read_bytes())
            work = Workspace(database)
            self.assertEqual(work.account()["digest"], account["digest"])
            self.assertTrue(work.enabled("claude"))
            self.assertEqual(work.preferences()["setup"], "claude")
            self.assertEqual(work.profile(custom.id), custom)
            self.assertEqual(work.profile(original.id).knowledge, "This agent knows the red planet.")
            self.assertEqual(len(work.profiles()), 3)
            self.assertNotIn("red planet", work.profile("sami-body").prompt())
            self.assertNotIn("1122 Academy", custom.prompt())
            self.assertNotIn("cedar box", original.prompt())
            self.assertIn("upper body", custom.prompt())
            self.assertIn("on-screen face", original.prompt())
            work.provision("me@example.test", password, reset=True)
            self.assertNotEqual(account["salt"], work.account()["salt"])
            self.assertNotEqual(account["digest"], work.account()["digest"])
            work.close()

    def test_validation_and_conflict(self):
        work = Workspace()
        self.addCleanup(work.close)
        for field, value in (
            ("name", " "),
            ("role", []),
            ("avatar", "unknown"),
            ("knowledge", "t" * 32001),
            ("definition", "\0"),
            ("provider", "other"),
            ("greeting", 12345),
            ("name", "\ud800"),
        ):
            with self.subTest(field=field), self.assertRaises(Invalid):
                work.save({**FIXTURE, field: value})
        with self.assertRaises(Invalid):
            work.save({**FIXTURE, "version": True}, "sami-face")
        profile = work.profile("sami-face")
        with self.assertRaises(Invalid):
            work.save({**profile.admin(), "avatar": "body"}, profile.id)
        with self.assertRaises(Invalid):
            work.delete(profile.id, profile.admin())
        self.assertNotIn("Sami", dataclasses.replace(profile, name="Reed").welcome)
        self.assertEqual([item.name for item in work.profiles()], ["Sami Face", "Sami Body"])


class Voice:
    def __init__(self):
        self.log = []
        self.references = []

    def prepare(self, *, reference=None):
        pass

    def release(self):
        pass

    def say(self, text, *, focus, expression, avatar="face", reference=None):
        self.log.append((text, avatar))
        self.references.append(reference)
        return Speech(b"\0\0" * 2400, [0, 1, 2], [0, 0.04, 0.095])


class Conversation:
    def __init__(self, key, instructions):
        self.key = key
        self.instructions = instructions

    async def open(self):
        pass

    async def close(self):
        pass

    async def reply(self, utterance):
        yield Line("Check the cedar box." if "cedar box" in self.instructions else "Welcome to the academy.")


class AdminAPI(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.password = secrets.token_urlsafe(24)
        cls.email = "local@example.test"
        temp = Workspace()
        temp.provision(cls.email, cls.password)
        cls.account = tuple(temp.account())
        temp.close()

    async def asyncSetUp(self):
        work = Workspace()
        with work.db:
            work.db.execute("INSERT INTO admin VALUES (1,?,?,?)", self.account)
        self.voice = Voice()
        self.app = create_app(0, self.voice, None, workspace=work)
        self.studio = self.app[STUDIO]
        self.studio.providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})
        self.server = TestServer(self.app, host="127.0.0.1")
        await self.server.start_server()
        self.app[SYS]["port"] = self.server.port
        self.base = str(self.server.make_url("/")).rstrip("/")
        self.api = self.base + "/admin/api/"
        self.client = ClientSession(cookie_jar=CookieJar(unsafe=True))
        self.headers = {"Origin": self.base}

    async def asyncTearDown(self):
        await self.client.close()
        await self.server.close()

    async def request(self, method, path, body=None, *, status=200, headers=None):
        async with self.client.request(
            method, self.api + path, json=body, headers=self.headers if headers is None else headers
        ) as response:
            self.assertEqual(response.status, status, await response.text())
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            return await response.json()

    async def login(self):
        data = {"email": self.email, "password": self.password}
        async with self.client.post(self.api + "login", json=data, headers=self.headers) as result:
            self.assertEqual(result.status, 200)
            cookie = result.cookies[self.studio.cookie]
            self.assertTrue(cookie["httponly"])
            self.assertEqual(cookie["samesite"], "Strict")
            body = await result.json()
            self.assertEqual(body["email"], self.email)
            self.assertNotIn(self.password, str(body))
            self.headers["X-CSRF-Token"] = body["csrf"]
            return cookie.value

    async def test_private_data_and_calls_require_authentication(self):
        self.assertFalse((await self.request("GET", "session"))["signedIn"])
        for path in ("workspace", "agents/sami-face", "agents/sami-body"):
            await self.request("GET", path, status=401)
        for path in ("providers/claude", "settings", "agents/sami-body"):
            await self.request("PUT", path, {}, status=401)
        await self.request("POST", "agents", FIXTURE, status=401)
        await self.request("POST", "draft", {}, status=401)
        for path in [
            "/.work/studio/workspace.sqlite3",
            "/media/body/distance.npy",
            "/admin/guide.txt",
            "/academy.txt",
        ]:
            async with self.client.get(self.base + path) as result:
                self.assertEqual(result.status, 404)
        async with self.client.get(self.base + "/call/sami-body", allow_redirects=False) as result:
            self.assertEqual((result.status, result.headers["Location"]), (302, "/admin"))
        async with self.client.get(self.base + "/status?agent=sami-body") as result:
            self.assertEqual(result.status, 401)
        async with self.client.get(self.base + "/status") as result:
            public = await result.json()
            self.assertEqual(public["agent"]["id"], "sami-face")
            self.assertNotIn("knowledge", public["agent"])
            self.assertNotIn("definition", public["agent"])
            self.assertNotIn("Sahara", str(public))
        with self.assertRaises(WSServerHandshakeError) as error:
            await self.client.ws_connect(self.base + "/ws?agent=sami-body", origin=self.base)
        self.assertEqual(error.exception.status, 401)
        self.studio.providers.probe.assert_awaited_once_with("codex", refresh=False)

    async def test_member_scope_and_revocation(self):
        await self.login()
        org = await self.request("POST", "organizations", {"name": "North", "agents": ["sami-body"]})
        other = await self.request("POST", "organizations", {"name": "South", "agents": ["sami-face"]})
        await self.request("POST", "organizations", {"name": "NORTH"}, status=409)
        await self.request("POST", "organizations", {"name": "Test", "agents": ["absent"]}, status=400)
        path = "organizations/" + org["id"]
        password = secrets.token_urlsafe(18)
        user = dict(email="someone@example.test", password=password)
        result = await self.request("POST", path + "/users", user)
        self.assertNotIn(password, str(result))
        member = result["organizations"][0]["users"][0]["id"]
        await self.request("DELETE", "organizations/" + other["id"] + "/users/" + member, {}, status=400)
        await self.request("POST", path + "/users", user, status=409)
        async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
            async with client.post(self.api + "login", headers=self.headers, json=user) as response:
                info = await response.json()
                self.assertEqual(info["role"], "member")
            headers = {"Origin": self.base, "X-CSRF-Token": info["csrf"]}
            async with client.get(self.api + "workspace") as response:
                workspace = await response.json()
                self.assertEqual(set(workspace), {"agents", "organization"})
                self.assertEqual(workspace["organization"], "North")
                self.assertEqual([agent["id"] for agent in workspace["agents"]], ["sami-body"])
                self.assertNotIn("knowledge", str(workspace))
            for url in (
                self.api + "agents/sami-body",
                self.api + "portraits/sami-face/profile.jpeg",
                self.base + "/status",
                self.base + "/call/sami-face",
            ):
                async with client.get(url) as result:
                    self.assertEqual(result.status, 403)
            for url in ("organizations", path + "/users", "agents", "draft"):
                async with client.post(self.api + url, headers=headers, json={}) as result:
                    self.assertEqual(result.status, 403)
            async with client.put(
                self.api + "agents/sami-body/cdn", headers=headers, json={"enabled": True}
            ) as result:
                self.assertEqual(result.status, 403)
            with self.assertRaises(WSServerHandshakeError):
                await client.ws_connect(self.base + "/ws?agent=sami-face", origin=self.base)
            with patch("call.server.make_agent", side_effect=Conversation):
                async with client.ws_connect(self.base + "/ws?agent=sami-body", origin=self.base) as ws:
                    self.assertEqual((await ws.receive_json())["type"], "ready")
                    await self.request("PUT", path, dict(name="North", version=1, agents=[]))
                    self.assertEqual((await ws.receive_json(timeout=7))["type"], "fatal")
            async with client.get(self.base + "/status?agent=sami-body") as result:
                self.assertEqual(result.status, 403)
            await self.request("PUT", path + "/users/" + member, dict(password=secrets.token_urlsafe(20)))
            async with client.get(self.api + "workspace") as result:
                self.assertEqual(result.status, 401)
        await self.request("DELETE", path, dict(version=2))
        self.assertIsNone(self.studio.directory.member(user["email"]))
        self.assertIsNotNone(self.studio.store.profile("sami-body"))

    async def test_admin_views_an_organization_as_its_members_do(self):
        await self.request("GET", "organizations/absent/view", status=401)
        await self.login()
        org = await self.request("POST", "organizations", {"name": "North", "agents": ["sami-body"]})
        path = "organizations/" + org["id"]
        view = await self.request("GET", path + "/view")
        self.assertEqual(view, {"organization": "North", "agents": [view["agents"][0]]})
        self.assertEqual(view["agents"][0]["id"], "sami-body")
        self.assertNotIn("knowledge", str(view))
        user = dict(email="viewer@example.test", password=secrets.token_urlsafe(18))
        await self.request("POST", path + "/users", user)
        async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
            async with client.post(self.api + "login", headers=self.headers, json=user) as response:
                self.assertEqual(response.status, 200)
            async with client.get(self.api + "workspace") as response:
                self.assertEqual(await response.json(), view)
            async with client.get(self.api + path + "/view") as response:
                self.assertEqual(response.status, 403)
        await self.request("PUT", path, dict(name="North", version=1, agents=[]))
        self.assertEqual((await self.request("GET", path + "/view"))["agents"], [])
        await self.request("GET", "organizations/absent/view", status=400)

    async def test_assign_platform_account_to_multiple_organizations(self):
        await self.request("GET", "users", status=401)
        await self.login()
        first = await self.request("POST", "organizations", dict(name="First", agents=["sami-body"]))
        second = await self.request(
            "POST", "organizations", dict(name="Second", agents=["sami-face", "sami-body"])
        )
        one = "organizations/" + first["id"] + "/users"
        two = "organizations/" + second["id"] + "/users"
        credentials = dict(email="member@example.test", password=secrets.token_urlsafe(24))
        await self.request("POST", one, credentials)
        listing = (await self.request("GET", "users"))["users"]
        self.assertEqual(len(listing), 2)
        self.assertTrue(all(set(row) == {"email", "id", "role"} for row in listing))
        admin = next(row for row in listing if row["role"] == "admin")
        account = next(row for row in listing if row["role"] == "member")
        user = dict(userId=account["id"])
        before = tuple(self.studio.directory.account(credentials["email"]))
        await self.request("POST", two, dict(userId="unknown"), status=400)
        await self.request("POST", two, dict(**user, password=secrets.token_urlsafe(24)), status=400)
        await self.request("POST", two, user)
        await self.request("POST", two, user, status=409)
        self.assertEqual(tuple(self.studio.directory.account(credentials["email"])), before)
        async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
            async with client.post(self.api + "login", json=credentials, headers=self.headers) as response:
                self.assertEqual((await response.json())["role"], "member")
            async with client.get(self.api + "users") as response:
                self.assertEqual(response.status, 403)
            async with client.get(self.api + "workspace") as response:
                data = await response.json()
                self.assertEqual([team["name"] for team in data["teams"]], ["First", "Second"])
                self.assertEqual(len(data["agents"]), 2)
                self.assertNotIn(self.email, str(data))
            await self.request("DELETE", two + "/" + account["id"], {})
            for name, code in [("sami-face", 403), ("sami-body", 200)]:
                async with client.get(self.base + "/status?agent=" + name) as response:
                    self.assertEqual(response.status, code)
            await self.request("DELETE", one + "/" + account["id"], {})
            async with client.get(self.api + "workspace") as response:
                self.assertEqual(response.status, 401)
            self.assertIn(account, (await self.request("GET", "users"))["users"])
            await self.request("POST", two, user)
            async with client.post(self.api + "login", json=credentials, headers=self.headers) as response:
                self.assertEqual(response.status, 200)
        await self.request("POST", one, dict(userId=admin["id"]))
        await self.request(
            "PUT", one + "/" + admin["id"], dict(password="arbitrary-new-password"), status=400
        )
        await self.request("DELETE", one + "/" + admin["id"], {})
        self.assertEqual((await self.request("GET", "session"))["role"], "admin")

    async def test_cdn_isolation_rotation_and_revocation(self):
        await self.login()
        item = await self.request("POST", "agents", FIXTURE, status=201)
        path = "agents/" + item["id"] + "/cdn"
        site = "https://school.example"
        for bad in (
            "*",
            "http://example.com",
            "https://a.example/path",
            "https://a.example;",
            "https://u@example.com",
        ):
            await self.request("PUT", path, dict(enabled=True, origins=[bad]), status=400)
        data = await self.request("PUT", path, dict(enabled=True, origins=[site + "/"]))
        token = data["publications"][item["id"]]["token"]
        async with ClientSession() as guest:
            script = self.base + "/cdn/" + token + ".js"
            embed = self.base + "/embed/" + token
            async with guest.get(script) as result:
                self.assertEqual(result.headers["Cross-Origin-Resource-Policy"], "cross-origin")
                self.assertNotIn(FIXTURE["knowledge"], await result.text())
            async with guest.get(embed, headers={"Referer": "https://other.example/"}) as result:
                self.assertEqual(result.status, 403)
            async with guest.get(embed, headers={"Referer": site + "/"}) as result:
                self.assertEqual(result.status, 200)
                self.assertIn("frame-ancestors " + site + ";", result.headers["Content-Security-Policy"])
                self.assertNotIn("X-Frame-Options", result.headers)
                ticket = (await result.text()).split('data-widget="')[1].split('"')[0]
            root = self.base + "/widget/" + ticket + "/"
            async with guest.get(root + "status") as result:
                self.assertEqual((await result.json())["agent"]["id"], item["id"])
            async with guest.get(root + "status?agent=sami-face") as result:
                self.assertEqual(result.status, 403)
            with self.assertRaises(WSServerHandshakeError):
                await guest.ws_connect(root + "ws", origin=site)
            with patch("call.server.make_agent", side_effect=Conversation):
                async with guest.ws_connect(root + "ws", origin=self.base) as ws:
                    self.assertEqual((await ws.receive_json())["type"], "ready")
                    while (await ws.receive_json(timeout=7))["type"] != "complete":
                        pass
                    session = next(iter(self.app[SYS]["calls"]))
                    self.assertTrue(session.embedded)
                    self.assertIsNone(session.lab_manager)
                    self.assertFalse(session.web_enabled)
                    result = await self.request(
                        "PUT", path, dict(enabled=True, origins=[site], token=token, rotate=True)
                    )
                    self.assertEqual((await ws.receive_json(timeout=7))["type"], "fatal")
            new = result["publications"][item["id"]]["token"]
            self.assertNotEqual(token, new)
            async with guest.get(root + "status") as result:
                self.assertEqual(result.status, 403)
            async with guest.get(script) as result:
                self.assertEqual(result.status, 404)
            await self.request("PUT", path, dict(enabled=False, token=new))
            self.assertFalse(self.studio.directory.publications())

    def install_flash(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        store = self.studio.store
        folder = portrait_fixture(store, temp.name).rename(Path(temp.name) / "flash")
        source = Path(__file__).parents[1] / "flash"
        (folder / "details.json").write_bytes((source / "details.json").read_bytes())
        sampled_voice(folder)
        store.install_portrait("flash", json.loads((source / "profile.json").read_text()))

    async def test_published_flash_uses_call_only_access(self):
        self.install_flash()
        await self.login()
        self.studio.widgets.public = "https://calls.example"
        site = "https://school.example"
        await self.request("PUT", "agents/flash/cdn", dict(enabled=True, origins=[site]))
        token = self.studio.directory.publications()["flash"]["token"]
        proxy = {"Host": "calls.example"}
        async with ClientSession() as guest:
            async with guest.get(self.base + "/status", headers=proxy) as r:
                self.assertEqual(r.status, 401)
            async with guest.get(
                self.base + "/embed/" + token, headers={**proxy, "Referer": site + "/"}
            ) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("wss://calls.example", r.headers["Content-Security-Policy"])
                ticket = (await r.text()).split('data-widget="')[1].split('"')[0]
            prefix = self.base + "/widget/" + ticket + "/"
            async with guest.get(prefix + "status", headers=proxy) as r:
                data = await r.json()
                self.assertTrue(data["agent"]["card"]["readOnly"])
                self.assertFalse(data["agent"]["card"]["topics"])
                self.assertFalse(data["brave"])
            for name, status in [("profile.jpeg", 200), ("voice.npz", 404), ("details.json", 404)]:
                async with guest.get(prefix + "media/" + name, headers=proxy) as r:
                    self.assertEqual(r.status, status)
            runner = self.app[SYS]["lab_controller"].run = AsyncMock()
            with patch("call.server.make_agent", side_effect=Conversation):
                async with guest.ws_connect(
                    prefix + "ws", headers=proxy, origin=self.studio.widgets.public
                ) as ws:
                    while (await ws.receive_json(timeout=6))["type"] != "complete":
                        pass
                    self.assertIsNone(next(iter(self.app[SYS]["calls"])).lab_manager)
                    questions = (
                        "Restart all labs",
                        "Shut down lab 1 row 2",
                        "Restart lab1r2",
                        "What percentage of machines are offline?",
                        "How can I study for my exam?",
                    )
                    for n, text in enumerate(questions, 1):
                        await ws.send_json({"type": "say", "id": n, "text": text})
                        reply = []
                        while (msg := await ws.receive_json(timeout=6))["type"] != "complete":
                            self.assertNotEqual(msg["type"], "lab")
                            reply.append(msg.get("delta", ""))
                        expected = "Welcome to the academy" if n == len(questions) else "administrator"
                        self.assertIn(expected, "".join(reply))
            runner.assert_not_called()

    async def test_origin_csrf_logout_and_expiration(self):
        data = {"email": self.email, "password": self.password}
        for headers in ({}, {"Origin": "http://127.0.0.1:9876"}):
            await self.request("POST", "login", data, status=403, headers=headers)
        await self.request("POST", "login", dict(data, password="wrong"), status=401)
        old = await self.login()
        self.assertTrue((await self.request("GET", "session"))["signedIn"])
        await self.request("POST", "agents", FIXTURE, headers={"Origin": self.base}, status=403)
        await self.request("POST", "logout", {}, headers=dict(self.headers, Origin="null"), status=403)
        await self.request("POST", "logout", {})
        self.assertNotIn(old, self.studio.sessions)
        await self.request(
            "GET", "workspace", status=401, headers={"Cookie": self.studio.cookie + "=" + old}
        )
        fresh = await self.login()
        self.studio.sessions[fresh].last -= 3601
        await self.request("GET", "workspace", status=401)
        self.assertNotIn(fresh, self.studio.sessions)

    async def test_throttling_input_validation_and_account_reset(self):
        self.studio.attempts = [time.monotonic()] * 7
        await self.request("POST", "login", {"email": self.email, "password": "wrong"}, status=429)
        self.studio.attempts.clear()
        await self.login()
        await self.request("POST", "agents", ["bad"], status=400)
        await self.request("POST", "agents", dict(FIXTURE, name=""), status=400)
        await self.request("PUT", "settings", {"setup": "other"}, status=400)
        await self.request("PUT", "providers/claude", {"connected": "yes"}, status=400)
        with self.studio.store.db:
            self.studio.store.db.execute("UPDATE admin SET salt=randomblob(32)")
        await self.request("GET", "workspace", status=401)

    async def test_crud_and_agent_independence(self):
        await self.login()
        listing = await self.request("GET", "workspace")
        self.assertEqual([a["avatar"] for a in listing["agents"]], ["face", "body"])
        self.assertNotIn("knowledge", json.dumps(listing))
        created = await self.request("POST", "agents", FIXTURE, status=201)
        path = "agents/" + created["id"]
        self.assertEqual(created, await self.request("GET", path))
        self.assertEqual(created["role"], FIXTURE["role"])
        updated = await self.request("PUT", path, {**created, "knowledge": "Updated", "avatar": "face"})
        self.assertEqual(updated["version"], created["version"] + 1)
        self.assertEqual(updated["knowledge"], "Updated")
        await self.request("PUT", path, created, status=409)
        await self.request("DELETE", path, created, status=409)
        self.assertEqual(updated, await self.request("GET", path))
        await self.request("DELETE", path, updated)
        await self.request("GET", path, status=404)
        face = await self.request("GET", "agents/sami-face")
        body = await self.request("GET", "agents/sami-body")
        await self.request("PUT", "agents/sami-face", dict(face, knowledge="New knowledge"))
        self.assertEqual(body, await self.request("GET", "agents/sami-body"))
        await self.request("DELETE", "agents/sami-body", body, status=400)

    async def test_portrait_is_private_and_cannot_use_remote_video(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        store = self.studio.store
        folder = portrait_fixture(store, temp.name)
        profile = store.install_portrait("reed", FIXTURE)
        self.app[SYS]["live"] = True
        url = self.api + "portraits/reed/"
        (folder / "opening.json").write_text("{}")
        for name in portraits.POSE_FILES:
            (folder / name).write_bytes(b"example portrait data")
        for path in (
            "profile.jpeg",
            "motion.json",
            "face/blink-blink.webp",
            "atlas.webp",
            *portraits.POSE_FILES,
        ):
            async with self.client.get(url + path) as response:
                self.assertEqual(response.status, 401)
        async with self.client.get(self.base + "/status?agent=reed") as response:
            self.assertEqual(response.status, 401)
        await self.login()
        async with self.client.get(self.base + "/status?agent=reed") as response:
            data = await response.json()
            self.assertEqual(data["video"], "local")
            self.assertTrue(data["agent"]["preparedPoses"])
            self.assertEqual(data["agent"]["card"]["email"], "reed@example.test")
            for private in ("pronunciation", "extra", "knowledge", "definition"):
                self.assertNotIn(private, json.dumps(data))
        async with self.client.get(self.base + "/status") as response:
            public = await response.json()
            self.assertEqual(public["video"], "live")
            self.assertNotIn("card", public["agent"])
        for name in (
            "profile.jpeg",
            "motion.json",
            "face/nod-neutral.webp",
            "atlas.webp",
            *portraits.POSE_FILES,
        ):
            async with self.client.get(url + name) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                expected = (folder / name).read_bytes()
                self.assertEqual(await response.read(), expected)
        # An incomplete cache falls back to the original WebP. Neither a
        # shortcut to private data nor a leftover first half can be served.
        second = folder / portraits.POSE_FILES[1]
        second.unlink()
        second.symlink_to(folder / "details.json")
        async with self.client.get(self.base + "/status?agent=reed") as response:
            self.assertNotIn("preparedPoses", (await response.json())["agent"])
        for path in (
            *portraits.POSE_FILES,
            "details.json",
            "profile.json",
            "voice.npz",
            "opening.json",
            "face/extra.webp",
            "unknown",
        ):
            async with self.client.get(url + path) as response:
                self.assertEqual(response.status, 404)
        await self.request("POST", "agents", dict(FIXTURE, avatar="portrait"), status=400)
        with patch("call.server.make_agent", side_effect=Conversation):
            async with self.client.ws_connect(self.base + "/ws?agent=reed", origin=self.base) as ws:
                greeting = await ws.receive_json()
                self.assertTrue(greeting["synthesized"])
                self.assertFalse(greeting["live"])
                self.assertIn("Reed", greeting["greeting"])
                speech = await ws.receive_json()
                self.assertEqual(speech["type"], "speech")
                self.assertIn("Reed", speech["text"])
                self.assertIn("Read", self.voice.log[-1][0])
                self.assertEqual(self.voice.log[-1][1], "portrait")
        await self.request("DELETE", "agents/reed", profile.admin())
        self.assertTrue((folder / "profile.jpeg").is_file())
        async with self.client.get(url + "profile.jpeg") as response:
            self.assertEqual(response.status, 404)

    async def test_flash_actions_are_private_and_bypass_the_provider(self):
        self.install_flash()
        runner = AsyncMock(return_value={"hosts": ["lab2r1s2"], "digest": "a" * 64})
        self.app[SYS]["lab_controller"].run = runner
        url = self.base + "/ws?agent=flash"
        with self.assertRaises(WSServerHandshakeError):
            await self.client.ws_connect(url, origin=self.base)
        await self.login()
        async with self.client.get(self.base + "/status?agent=flash") as response:
            card = (await response.json())["agent"]["card"]
            self.assertTrue(card["modeledVoice"] and card["labManager"])
            self.assertIn("Shut down row", card["topics"])
            self.assertNotIn("email", card)
        with (
            patch("call.server.make_agent", side_effect=Conversation),
            patch.object(Conversation, "reply", side_effect=AssertionError),
        ):
            async with self.client.ws_connect(url, origin=self.base) as ws:
                while (await ws.receive_json(timeout=4))["type"] != "complete":
                    pass

                async def ask(n, text):
                    await ws.send_json({"type": "say", "id": n, "text": text})
                    packets = []
                    while (msg := await ws.receive_json(timeout=4))["type"] != "complete":
                        self.assertNotIn(msg["type"], ("fatal", "error", "research"))
                        packets.append(msg)
                    cards = [p["card"] for p in packets if p["type"] == "lab"]
                    if cards and cards[-1]["kind"] == "preview":
                        self.assertFalse(any(cards[-1]["code"] in p.get("text", "") for p in packets))
                    return cards

                seat = (await ask(1, "Restart lab 2 row 1 seat 2"))[-1]
                self.assertEqual(seat["kind"], "preview")
                self.assertEqual(seat["hosts"], ["lab2r1s2"])
                self.assertEqual(await ask(2, "Cancel"), [])
                self.assertEqual(await ask(3, "Create an exam"), [])
                runner.assert_awaited_once()
                for n, operation in ((4, "restart"), (6, "shutdown")):
                    hosts = ["lab2r1s1", "lab2r1s2"]
                    runner.return_value = {"hosts": hosts, "digest": "b" * 64}
                    preview = (await ask(n, f"{operation} lab 2 row 1"))[-1]
                    self.assertEqual(preview["operation"], operation)
                    self.assertEqual(preview["label"], "Lab 2, row 1")
                    self.assertEqual(preview["hosts"], hosts)
                    runner.return_value = {"hosts": hosts, "confirmed": hosts}
                    result = (await ask(n + 1, f"Confirm {operation} " + preview["code"]))[-1]
                    self.assertEqual(result["kind"], operation)
                    runner.assert_awaited_with(operation, labs.Target(("lab2",), row=1), "b" * 64)
        self.assertEqual(runner.await_count, 5)

    async def test_flash_conversation_can_reason_from_counts_without_operating(self):
        self.install_flash()
        await self.login()
        hosts = ["lab1r2s1", "lab1r2s2", "lab1r2s3", "lab1r2s4"]
        runner = self.app[SYS]["lab_controller"].run = AsyncMock(
            return_value=dict(hosts=hosts, reachable=hosts[:3], failed=[])
        )
        prompts = []

        async def converse(_, prompt):
            prompts.append(prompt)
            # Even a command in a provider response must stay conversational.
            yield Line("Shut down lab 1 row 2.")

        with (
            patch("call.server.make_agent", side_effect=Conversation),
            patch.object(Conversation, "reply", converse),
            patch.object(self.studio.vault, "credentials", return_value=[{"id": "unrelated"}]),
        ):
            async with self.client.ws_connect(self.base + "/ws?agent=flash", origin=self.base) as ws:
                while (await ws.receive_json(timeout=4))["type"] != "complete":
                    pass
                session = next(iter(self.app[SYS]["calls"]))
                self.assertIsNone(session.operator)
                self.assertFalse(session.research.interactive)
                self.assertIn("any topic", session.agent.instructions)
                questions = [
                    "How do computers work?",
                    "Is it safe to restart a computer?",
                    "Check lab 1 row 2",
                    "In percentage, how many machines are not reachable?",
                    "What if one of those machines came back online?",
                ]
                for n, question in enumerate(questions, 1):
                    await ws.send_json({"type": "say", "id": n, "text": question})
                    reply = []
                    while (msg := await ws.receive_json(timeout=4))["type"] != "complete":
                        self.assertNotIn(msg["type"], ("fatal", "error", "action", "research"))
                        if n not in (3, 4):
                            self.assertNotEqual(msg["type"], "lab")
                        reply.append(msg.get("delta", ""))
                    if n == 4:
                        self.assertIn("25%", "".join(reply))
        self.assertEqual(prompts[:2], questions[:2])
        self.assertEqual(prompts[2]["currentCallerMessage"], questions[-1])
        self.assertEqual(prompts[2]["lastLabCheck"]["counts"][0]["unreachable"], 1)
        self.assertNotIn("lab1r2s", json.dumps(prompts))
        runner.assert_awaited_once_with("ansible", labs.Target(("lab1",), row=2))

    async def test_recorded_speaker_stays_with_its_portrait(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        store = self.studio.store
        folder = portrait_fixture(store, temp.name)
        ref = sampled_voice(folder)
        details = folder / "details.json"
        details.write_text(json.dumps({**json.loads(details.read_text()), "voice": "sampled"}))
        store.install_portrait("reed", FIXTURE)
        url = self.api + "portraits/reed/voice.npz"
        async with self.client.get(url) as result:
            self.assertEqual(result.status, 401)
        await self.login()
        async with self.client.get(url) as result:
            self.assertEqual(result.status, 404)
        async with self.client.get(self.base + "/status?agent=reed") as result:
            body = await result.json()
            self.assertTrue(body["agent"]["card"]["modeledVoice"])
            self.assertNotIn(ref.signature, json.dumps(body))
        with patch("call.server.make_agent", side_effect=Conversation) as factory:
            for name in ("reed", "sami-face"):
                async with self.client.ws_connect(self.base + "/ws?agent=" + name, origin=self.base) as ws:
                    self.assertEqual((await ws.receive_json())["type"], "ready")
                    instructions = factory.call_args.args[1]
                    self.assertNotIn(ref.signature, instructions)
                    self.assertEqual("AI-generated from recordings" in instructions, name == "reed")
                    if name == "reed":
                        self.assertEqual((await ws.receive_json())["type"], "speech")
                        self.assertEqual((await ws.receive_json())["type"], "complete")
                    await ws.send_json({"type": "say", "id": 1, "text": "Hello", "reference": "reed"})
                    while (await ws.receive_json(timeout=4))["type"] != "complete":
                        pass
        self.assertEqual(
            [r.signature if r else None for r in self.voice.references], [ref.signature, ref.signature, None]
        )

    async def test_provider_choice_setup_and_actual_call(self):
        await self.login()
        settings = {"setup": "claude", "conversation": "codex", "version": 1}
        await self.request("PUT", "settings", settings, status=400)
        await self.request("PUT", "providers/claude", {"connected": True})
        result = await self.request("PUT", "settings", settings)
        self.assertEqual(result["settings"]["version"], 2)
        await self.request("PUT", "settings", settings, status=409)
        draft = {k: FIXTURE[k] for k in ("role", "definition", "greeting")}
        writer = AsyncMock()
        writer.structured.return_value = draft
        with patch("call.providers.make_agent", return_value=writer) as maker:
            data = {**FIXTURE, "brief": "Help with books", "setup": "claude"}
            await self.request("POST", "draft", dict(data, setup="codex"), status=400)
            self.assertEqual(await self.request("POST", "draft", data), draft)
            self.assertEqual(maker.call_args.args[0], "claude")
            self.assertIn("cedar box", writer.structured.await_args.args[0])
            writer.close.assert_awaited_once()
        self.assertEqual(len(self.studio.store.profiles()), 2)
        item = await self.request("POST", "agents", dict(FIXTURE, provider="claude"), status=201)
        socket = self.base + "/ws?agent=" + item["id"]
        with patch("call.server.make_agent", side_effect=Conversation) as factory:
            async with self.client.ws_connect(socket + "&version=999", origin=self.base) as ws:
                self.assertEqual((await ws.receive_json())["type"], "fatal")
                factory.assert_not_called()
            async with self.client.ws_connect(socket, origin=self.base) as ws:
                hello = await ws.receive_json()
                self.assertEqual(hello["greeting"], FIXTURE["greeting"])
                self.assertTrue(hello["synthesized"])
                self.assertEqual(factory.call_args.args[0], "claude")
                for field in ("role", "definition", "knowledge"):
                    self.assertIn(FIXTURE[field], factory.call_args.args[1])
                self.assertEqual((await ws.receive_json())["type"], "speech")
                self.assertEqual((await ws.receive_json())["type"], "complete")
                await ws.send_json({"type": "say", "id": 1, "text": "Where do books go?"})
                self.assertEqual((await ws.receive_json())["type"], "thinking")
                self.assertIn("cedar box", (await ws.receive_json())["delta"])
                self.assertEqual((await ws.receive_json())["type"], "speech")
                self.assertEqual((await ws.receive_json())["type"], "complete")
                self.assertEqual(
                    self.voice.log, [(FIXTURE["greeting"], "body"), ("Check the cedar box.", "body")]
                )
                await self.request("POST", "logout", {})
                await ws.send_json({"type": "say", "id": 2, "text": "Again?"})
                self.assertEqual((await ws.receive_json())["type"], "fatal")
            async with self.client.ws_connect(self.base + "/ws", origin=self.base) as ws:
                self.assertEqual((await ws.receive_json())["type"], "ready")
                self.assertEqual(factory.call_args.args[0], "codex")
                self.assertNotIn("cedar box", factory.call_args.args[1])
