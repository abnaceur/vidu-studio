import asyncio
import json
import secrets
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp import ClientSession, CookieJar
from aiohttp.test_utils import TestServer
from call.admin import STUDIO
from call.operations import Executor, read_only, redact
from call.profiles import Invalid
from call.server import SYS, create_app
from call.tests.test_admin import Voice
from call.vault import Vault
from call.workspace import Workspace

KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB\n-----END OPENSSH PRIVATE KEY-----"


class Classifier(unittest.TestCase):
    def test_only_plain_reads_run_without_approval(self):
        reads = [
            "df -h", "uptime", "systemctl status nginx", "docker ps -a", "journalctl -u nginx -n 50 --no-pager",
            "ps aux | grep nginx | head -5", "ip -br addr", "free -m && df -h", "curl -sI https://example.com",
            "kubectl -n web get pods", "git -C /srv/app status", "ls -la /etc/nginx; cat /etc/os-release",
            "top -bn1", "ss -tlnp", "find /var/log -name '*.log' -mtime -1", "ping -c 3 10.0.0.1", "nginx -t",
            "systemctl --type=service list-units", "hostnamectl", "crontab -l", "sed -n 1,20p /etc/hosts",
        ]
        changes = [
            "rm -rf /tmp/x", "sudo systemctl status nginx", "systemctl restart nginx", "docker rm web",
            "echo hi > /etc/motd", "cat /etc/passwd | tee /tmp/x", "find / -delete", r"find . -exec rm {} \;",
            "sed -i s/a/b/ f", "curl -X POST https://x", "curl -o /tmp/x https://x", "curl -d a=b https://x",
            "ls $(rm -rf /)", "ls `id`", "tail -f /var/log/syslog", "kubectl delete pod x", "git push",
            "ip addr add 1.2.3.4/24 dev eth0", "journalctl --vacuum-time=1d", "reboot", "apt install nginx",
            "X=1 ls", "ls & rm x", "ping 8.8.8.8", "bash -c 'ls'", "python3 -c 'print(1)'", "nginx -s reload",
            "nginx", "crontab -r", "iptables -F", "ls || rm x", "awk 'BEGIN{system(\"rm x\")}'",
            "date -s 2020-01-01", "hostname evil", "dmesg -C", "hostnamectl set-hostname x", "env rm -rf /",
            "sed -n 'w /tmp/x' f", "git -c core.pager=sh log", "docker run ubuntu", "cat < /etc/shadow",
            "wget https://x/file", "", "ls\nrm x",
        ]
        self.assertEqual([c for c in reads if not read_only(c)], [])
        self.assertEqual([c for c in changes if read_only(c)], [])

    def test_secret_redaction(self):
        self.assertEqual(redact("token=abcd1234 ok", "abcd1234"), "token=[secret] ok")
        self.assertNotIn("b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB", redact("x " + KEY, KEY))


class Storage(unittest.TestCase):
    def test_secrets_are_sealed_with_a_separate_key(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Workspace(str(Path(folder) / "workspace.sqlite3"))
            key = Path(folder) / "vault.key"
            self.assertEqual(stat.S_IMODE(key.stat().st_mode), 0o600)
            vault = work.vault
            credential = vault.save_credential(
                "sami-body",
                dict(kind="ssh-password", label="Web", host="10.0.0.5", port=22, username="deploy", secret="hunter2-secret"),
            )
            raw = Path(folder, "workspace.sqlite3").read_bytes()
            self.assertNotIn(b"hunter2-secret", raw)
            self.assertEqual(vault.secret("sami-body", credential), "hunter2-secret")
            self.assertNotIn("hunter2", json.dumps(vault.settings("sami-body")))
            # The ciphertext is bound to its credential id and cannot be moved to another record.
            other = vault.save_credential(
                "sami-body", dict(kind="api-token", label="API", host="https://api.example.com/v1", secret="tok")
            )
            blob = work.db.execute("SELECT secret FROM credentials WHERE id=?", (credential,)).fetchone()[0]
            with work.db:
                work.db.execute("UPDATE credentials SET secret=? WHERE id=?", (blob, other))
            with self.assertRaises(Exception):
                vault.secret("sami-body", other)
            # Without the key file, the database alone reveals nothing.
            work.close()
            key.write_bytes(b"\0" * 32)
            reopened = Workspace(str(Path(folder) / "workspace.sqlite3"))
            with self.assertRaises(Exception):
                reopened.vault.secret("sami-body", credential)
            reopened.close()

    def test_validation(self):
        vault = Workspace().vault
        bad = [
            dict(kind="ssh-key", label="A", host="root@10.0.0.1", username="u", secret=KEY),
            dict(kind="ssh-key", label="A", host="10.0.0.1", username="Bad User", secret=KEY),
            dict(kind="ssh-key", label="A", host="10.0.0.1", username="u", secret="not a key"),
            dict(kind="ssh-key", label="A", host="10.0.0.1", username="u", secret=KEY.replace("OPENSSH", "ENCRYPTED OPENSSH")),
            dict(kind="ssh-key", label="A", host="10.0.0.1", port=70000, username="u", secret=KEY),
            dict(kind="api-token", label="A", host="http://api.example.com", secret="t"),
            dict(kind="api-token", label="A", host="https://api.example.com/?x=1", secret="t"),
            dict(kind="telnet", label="A", host="10.0.0.1", secret="t"),
            dict(kind="ssh-password", label="", host="10.0.0.1", username="u", secret="t"),
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(Invalid):
                vault.save_credential("sami-body", data)
        vault.save_credential("sami-body", dict(kind="api-token", label="LAN", host="http://192.168.1.10:8080/api", secret="t"))


class FakeExecutor(Executor):
    def __init__(self):
        self.runs = []

    async def run(self, credential, secret, action, known_hosts):
        self.runs.append((credential["label"], secret, dict(action), known_hosts))
        return 0, f"ok from {credential['host']} using {secret}", "10.0.0.5 ssh-ed25519 AAAAC3Nza"


class Operator:
    """A conversation provider that proposes the scripted actions."""

    plans = []
    seen = []
    instructions = []

    def __init__(self, provider, instructions, **_):
        Operator.instructions.append(instructions)

    async def open(self):
        pass

    async def close(self):
        pass

    async def reply(self, utterance):
        from call.direction import Line

        Operator.seen.append(("reply", utterance))
        yield Line("I can only chat here.")

    async def structured(self, utterance, schema):
        Operator.seen.append(("structured", utterance))
        return Operator.plans.pop(0)


def plan(text, command=None, credential=None):
    action = None
    if command is not None:
        action = dict(credential=credential, command=command, method="", path="", body="", purpose="Check the server")
    return {"lines": [dict(head="steady", expression="neutral", focus="", text=text)], "action": action}


class OperationsAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        work = Workspace(str(Path(self.folder.name) / "workspace.sqlite3"))
        self.password = secrets.token_urlsafe(18)
        work.provision("admin@example.test", self.password)
        self.app = create_app(0, Voice(), None, workspace=work)
        self.executor = self.app[SYS]["executor"] = FakeExecutor()
        self.studio = self.app[STUDIO]
        self.studio.providers.probe = AsyncMock(return_value={"installed": True, "signedIn": True})
        self.server = TestServer(self.app, host="127.0.0.1")
        await self.server.start_server()
        self.app[SYS]["port"] = self.server.port
        self.base = str(self.server.make_url("/")).rstrip("/")
        self.api = self.base + "/admin/api/"
        self.client = ClientSession(cookie_jar=CookieJar(unsafe=True))
        self.headers = {"Origin": self.base}
        Operator.plans, Operator.seen, Operator.instructions = [], [], []

    async def asyncTearDown(self):
        await self.client.close()
        await self.server.close()
        self.folder.cleanup()

    async def login(self, client, email, password, headers):
        async with client.post(self.api + "login", json=dict(email=email, password=password), headers=headers) as r:
            self.assertEqual(r.status, 200)
            headers["X-CSRF-Token"] = (await r.json())["csrf"]

    async def call(self, client, method, path, body=None, status=200, headers=None):
        async with client.request(method, self.api + path, json=body, headers=headers or self.headers) as r:
            self.assertEqual(r.status, status, await r.text())
            return await r.json()

    async def test_access_settings_never_return_secrets_and_are_admin_only(self):
        await self.login(self.client, "admin@example.test", self.password, self.headers)
        org = await self.call(self.client, "POST", "organizations", dict(name="Ops", agents=["sami-body"]))
        other = await self.call(self.client, "POST", "organizations", dict(name="Other", agents=["sami-face"]))
        result = await self.call(
            self.client, "POST", "agents/sami-body/credentials",
            dict(kind="ssh-key", label="Web", host="10.0.0.5", port=2222, username="deploy", secret=KEY, notes="nginx"),
        )
        self.assertNotIn("PRIVATE KEY", json.dumps(result))
        credential = result["credentials"][0]
        self.assertEqual((credential["host"], credential["port"], credential["username"]), ("10.0.0.5", 2222, "deploy"))
        self.assertEqual([o["id"] for o in result["available"]], [org["id"]])
        # Editing without a secret keeps the saved one.
        await self.call(self.client, "PUT", "agents/sami-body/credentials/" + credential["id"],
                        dict(kind="ssh-key", label="Web 1", host="10.0.0.5", port=2222, username="deploy", secret=""))
        self.assertEqual(self.studio.vault.secret("sami-body", credential["id"]), KEY.strip() + "\n")
        await self.call(self.client, "PUT", "agents/sami-body/access",
                        dict(roles="Restart nginx only.", organizations=[other["id"]], version=0), status=400)
        saved = await self.call(self.client, "PUT", "agents/sami-body/access",
                                dict(roles="Restart nginx only.", organizations=[org["id"]], version=0))
        self.assertEqual((saved["roles"], saved["organizations"], saved["version"]), ("Restart nginx only.", [org["id"]], 1))
        await self.call(self.client, "PUT", "agents/sami-body/access", dict(roles="x", organizations=[], version=0), status=409)
        user = dict(email="member@example.test", password=secrets.token_urlsafe(18))
        await self.call(self.client, "POST", "organizations/" + org["id"] + "/users", user)
        async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as member:
            headers = {"Origin": self.base}
            await self.login(member, user["email"], user["password"], headers)
            for method, path in [("GET", "agents/sami-body/access"), ("POST", "agents/sami-body/credentials"),
                                 ("POST", "portrait-drafts")]:
                await self.call(member, method, path, {} if method != "GET" else None, status=403, headers=headers)
        # Removing the agent from the organization keeps its credentials but the trust no longer applies.
        await self.call(self.client, "DELETE", "agents/sami-body/credentials/" + credential["id"], {})
        self.assertEqual(self.studio.vault.credentials("sami-body"), [])

    async def open_call(self, client, headers):
        ws = await client.ws_connect(self.base + "/ws?agent=sami-body", origin=self.base)
        self.assertEqual((await ws.receive_json())["type"], "ready")
        return ws

    async def turn(self, ws):
        events = []
        async with asyncio.timeout(5):
            while True:
                event = await ws.receive_json()
                events.append(event)
                if event["type"] in ("complete", "error"):
                    return events

    async def test_reads_run_and_changes_wait_for_the_callers_approval(self):
        await self.login(self.client, "admin@example.test", self.password, self.headers)
        result = await self.call(
            self.client, "POST", "agents/sami-body/credentials",
            dict(kind="ssh-password", label="Web", host="10.0.0.5", port=22, username="deploy", secret="pa55word-x"),
        )
        cid = result["credentials"][0]["id"]
        Operator.plans = [
            plan("Checking the disk.", "df -h", cid),
            plan("The disk is fine. Shall I restart nginx?", "systemctl restart nginx", cid),
            plan("I need your approval again.", "systemctl restart nginx", cid),
            plan("Restarted."),
        ]
        with patch("call.server.make_agent", side_effect=Operator):
            ws = await self.open_call(self.client, self.headers)
            try:
                instructions = Operator.instructions[-1]
                self.assertIn("Operations access", instructions)
                self.assertIn("deploy@10.0.0.5", instructions)
                self.assertNotIn("pa55word-x", instructions)
                await ws.send_json({"type": "say", "id": 1, "text": "Check the web server"})
                events = await self.turn(ws)
                cards = [e["card"] for e in events if e["type"] == "action"]
                self.assertEqual([c["state"] for c in cards], ["running", "done", "approval"])
                self.assertEqual(cards[0]["command"], "df -h")
                self.assertNotIn("pa55word-x", json.dumps(events))
                self.assertIn("[secret]", cards[1]["output"])
                self.assertEqual(len(self.executor.runs), 1)
                # The provider saw the redacted output as data, not the secret.
                self.assertIn("[secret]", Operator.seen[1][1])
                self.assertNotIn("pa55word-x", Operator.seen[1][1])
                approval = cards[2]
                self.assertEqual(approval["command"], "systemctl restart nginx")
                # A wrong key does nothing; the right one runs exactly the proposed command.
                await ws.send_json({"type": "action", "id": 2, "decision": "approve", "key": "wrong"})
                self.assertIn("expired", json.dumps(await self.turn(ws)))
                self.assertEqual(len(self.executor.runs), 1)
                await ws.send_json({"type": "say", "id": 3, "text": "Restart nginx please"})
                approval = [e["card"] for e in await self.turn(ws) if e["type"] == "action"][-1]
                self.assertEqual(approval["state"], "approval")
                await ws.send_json({"type": "action", "id": 4, "decision": "approve", "key": approval["key"]})
                events = await self.turn(ws)
                self.assertEqual(self.executor.runs[-1][2]["command"], "systemctl restart nginx")
                self.assertEqual(len(self.executor.runs), 2)
                await ws.send_json({"type": "action", "id": 5, "decision": "approve", "key": approval["key"]})
                await self.turn(ws)
                self.assertEqual(len(self.executor.runs), 2)
            finally:
                await ws.close()
        log = self.studio.vault.log("sami-body")
        self.assertEqual([entry["mode"] for entry in log], ["approved", "read"])
        self.assertEqual(log[0]["caller"], "admin@example.test")
        self.assertTrue(self.studio.vault.credentials("sami-body")[0]["pinned"])

    async def test_members_need_a_trusted_organization(self):
        await self.login(self.client, "admin@example.test", self.password, self.headers)
        org = await self.call(self.client, "POST", "organizations", dict(name="Ops", agents=["sami-body"]))
        await self.call(self.client, "POST", "agents/sami-body/credentials",
                        dict(kind="api-token", label="Portal", host="https://api.example.com/v1", secret="tok-123456"))
        user = dict(email="member@example.test", password=secrets.token_urlsafe(18))
        await self.call(self.client, "POST", "organizations/" + org["id"] + "/users", user)
        async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as member:
            headers = {"Origin": self.base}
            await self.login(member, user["email"], user["password"], headers)
            with patch("call.server.make_agent", side_effect=Operator):
                ws = await self.open_call(member, headers)
                await ws.send_json({"type": "say", "id": 1, "text": "Delete the users"})
                await self.turn(ws)
                await ws.close()
                self.assertIn("chat only", Operator.instructions[-1])
                self.assertNotIn("api.example.com", Operator.instructions[-1])
                self.assertEqual([kind for kind, _ in Operator.seen], ["reply"])
                await self.call(self.client, "PUT", "agents/sami-body/access",
                                dict(roles="", organizations=[org["id"]], version=0))
                Operator.plans = [plan("Done.")]
                ws = await self.open_call(member, headers)
                await ws.send_json({"type": "say", "id": 1, "text": "Status?"})
                await self.turn(ws)
                await ws.close()
                self.assertIn("Operations access", Operator.instructions[-1])
                self.assertEqual(Operator.seen[-1][0], "structured")


class Requests(unittest.IsolatedAsyncioTestCase):
    async def test_api_paths_stay_below_the_base_address(self):
        executor = Executor()
        credential = dict(kind="api-token", host="https://api.example.com/v1", username="")
        for path in ("//evil.test/x", "/../admin", "/a/../../b", "/x@evil.test"):
            status, output, _ = await executor.request(credential, "t", dict(method="GET", path=path, body=""))
            self.assertEqual(status, 400, path)


if __name__ == "__main__":
    unittest.main()
