"""Isolated Codex app-server sessions for conversation, setup or public search."""

import asyncio
import contextlib
import json
import os
import re
import shutil
import tempfile

from .direction import MAX_RESPONSE, SCHEMA, DirectionError, Line, Lines
from .profiles import initial_profiles

GUIDE = initial_profiles()[0].prompt()


def provider_env(*, browser=False):
    allowed = {
        "HOME",
        "PATH",
        "USER",
        "LANG",
        "TMPDIR",
        "CODEX_HOME",
        "CLAUDE_CONFIG_DIR",
        "SYSTEMROOT",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
    if browser:
        allowed.update(
            {"DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "XAUTHORITY"}
        )
    return {k: v for k, v in os.environ.items() if k in allowed}


class AgentError(Exception):
    """Public, fixed error messages. Do not send raw provider exceptions to browsers."""


def issue(detail):
    msg = str(detail).lower()
    if any(s in msg for s in ("rate limit", "usage limit", "quota", "too many requests")):
        return AgentError("Codex has reached its usage limit. Try again when your allowance resets.")
    if any(s in msg for s in ("sign in", "login", "401", "authorization", "authenticate", "unauthorized")):
        return AgentError("Sign in on this computer with codex login, then call again.")
    return AgentError("Codex couldn't respond. Check your connection and Codex sign-in, then retry.")


class Agent:
    def __init__(self, instructions=GUIDE, *, search=False):
        self.instructions = instructions
        self.search = search
        self.searched = False
        self.folder = None
        self.process = self.thread = self.turn = None
        self.counter = 0
        self.requests = {}
        self.reader = None
        self.current = None
        self.closed = False
        self.busy = asyncio.Lock()

    async def open(self):
        exe = shutil.which("codex")
        if not exe:
            raise AgentError("Install the Codex CLI and run codex login on this computer.")
        self.folder = tempfile.TemporaryDirectory(prefix="1122-call-")
        cmd = [
            exe,
            "app-server",
            "--listen",
            "stdio://",
            "--disable",
            "apps",
            "--disable",
            "shell_tool",
            "--disable",
            "shell_snapshot",
            "--disable",
            "multi_agent",
            "-c",
            'web_search="live"' if self.search else 'web_search="disabled"',
            "-c",
            "mcp_servers={}",
            "-c",
            'history.persistence="none"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'model_reasoning_effort="low"',
        ]
        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self.folder.name,
            env=provider_env(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=4 * 1024 * 1024,
        )
        self.reader = asyncio.create_task(self._receive())
        await self.rpc(
            "initialize",
            {
                "clientInfo": {"name": "academy_call", "version": "1.0.0"},
                "capabilities": {"experimentalApi": True},
            },
        )
        await self._write({"method": "initialized", "params": {}})
        info = await self.rpc(
            "thread/start",
            {
                "cwd": self.folder.name,
                "ephemeral": True,
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "environments": [],
                "selectedCapabilityRoots": [],
                "baseInstructions": self.instructions,
                "developerInstructions": (
                    "Use only live web search. Return only the required JSON. No progress commentary."
                    if self.search
                    else "Follow the assigned instructions and required JSON format. Never call tools."
                ),
            },
        )
        self.thread = info["thread"]["id"]

    async def _write(self, payload):
        if self.closed or not self.process or self.process.returncode is not None:
            raise issue("closed")
        self.process.stdin.write((json.dumps(payload) + "\n").encode())
        await self.process.stdin.drain()

    async def rpc(self, method, params, max_wait=14):
        self.counter += 1
        req = self.counter
        fut = asyncio.get_running_loop().create_future()
        self.requests[req] = fut
        try:
            await self._write({"id": req, "method": method, "params": params})
            return await asyncio.wait_for(fut, max_wait)
        finally:
            self.requests.pop(req, None)

    async def _receive(self):
        try:
            async for line in self.process.stdout:
                event = json.loads(line)
                method = event.get("method")
                if "id" in event:
                    if method:
                        # Never grant a tool, filesystem or approval request.
                        await self._write(
                            {
                                "id": event["id"],
                                "error": {"code": -32601, "message": "Voice-only client. Request declined."},
                            }
                        )
                        continue
                    wait = self.requests.get(event["id"])
                    if wait and not wait.done():
                        if "error" in event:
                            wait.set_exception(issue(event["error"]))
                        else:
                            wait.set_result(event.get("result", {}))
                    continue
                args = event.get("params", {})
                if self.current is None or args.get("threadId") != self.thread:
                    continue
                if method in ("item/agentMessage/delta", "item/completed", "error", "turn/completed"):
                    self.current.put_nowait((method, args))
        finally:
            self.closed = True
            for q in self.requests.values():
                if not q.done():
                    q.set_exception(issue("closed"))
            if self.current is not None:
                self.current.put_nowait(("closed", {}))

    async def _stop(self, turn):
        if not self.closed:
            with contextlib.suppress(Exception):
                await self.rpc("turn/interrupt", {"threadId": self.thread, "turnId": turn}, 2)

    async def reply(self, utterance):
        """Stream validated lines to speech synthesis, one Codex turn per question."""
        lines = Lines()
        if isinstance(utterance, dict):
            utterance = json.dumps(utterance, ensure_ascii=False)
        try:
            async with contextlib.aclosing(self._deltas(utterance)) as chunks:
                async for chunk in chunks:
                    for line in lines.feed(chunk):
                        yield line
            lines.finish()
        except DirectionError as error:
            raise AgentError("I couldn’t finish that reply. Please try asking again.") from error

    async def structured(self, utterance, schema):
        async with contextlib.aclosing(self._deltas(utterance, schema)) as chunks:
            raw = "".join([delta async for delta in chunks])
        try:
            return json.loads(raw)
        except ValueError as error:
            raise AgentError("Codex returned an incomplete draft. Try again.") from error

    async def _deltas(self, utterance, schema=SCHEMA):
        """Yield actual assistant text deltas. Never expose tool arguments or reasoning."""
        async with self.busy:
            self.current = asyncio.Queue()
            emitted = 0
            try:
                async with asyncio.timeout(55):
                    started = await self.rpc(
                        "turn/start",
                        {
                            "threadId": self.thread,
                            "effort": "low",
                            "outputSchema": schema,
                            "input": [{"type": "text", "text": utterance}],
                        },
                    )
                    self.turn = started["turn"]["id"]
                    while True:
                        kind, data = await self.current.get()
                        if kind == "closed":
                            raise issue("closed")
                        turn = data.get("turn") or {}
                        if (data.get("turnId") or turn.get("id")) not in (self.turn, None):
                            continue
                        if kind == "item/agentMessage/delta":
                            delta = data["delta"]
                            emitted += len(delta)
                            if emitted > (MAX_RESPONSE if schema is SCHEMA else 12000):
                                raise AgentError("That answer ran long. Please ask for one part at a time.")
                            yield delta
                        elif kind == "item/completed":
                            item = data.get("item", {})
                            if self.search and item.get("type") == "webSearch":
                                self.searched = True
                            if item.get("type") == "agentMessage" and not emitted and item.get("text"):
                                emitted += len(item["text"])
                                yield item["text"]
                        elif kind == "error" and not data.get("willRetry"):
                            raise issue(data.get("error"))
                        elif kind == "turn/completed":
                            self.turn = None
                            if turn.get("status") != "completed" or not emitted:
                                raise issue(turn.get("error"))
                            return
            finally:
                turn, self.turn = self.turn, None
                self.current = None
                if turn:
                    await self._stop(turn)

    async def close(self):
        if self.process:
            self.closed = True
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 1.5)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), 2)
                except TimeoutError:
                    self.process.kill()
                    await self.process.wait()
            if self.reader:
                await asyncio.gather(self.reader, return_exceptions=True)
        if self.folder:
            self.folder.cleanup()


def phrases(text, final=False):
    """Consume complete speech units without splitting a number or a web address."""
    result = []
    while text:
        end = re.search(r'(?<!\bMr)(?<!\bDr)[.?!,;](?:[”"])?(?=\s)', text)
        at = end.end() if end else None
        if end and len(text[:at].split()) < 7 and "," in end.group():
            next_end = re.search(r"[.?!](?=\s)", text)
            at = next_end.end() if next_end else None
        if (at or len(text)) > 88:
            limit = at or len(text)
            at = text.rfind(" ", 25, 83)
            # Avoid leaving one or two words to be synthesized as a separate line.
            if at > 0 and len(text[at:limit].split()) < 3:
                split = text.rfind(" ", 25, limit // 2 + 9)
                pauses = [
                    m.start()
                    for m in re.finditer(r" (?=(?:and|but|while|so|with|or) )", text[:at])
                    if m.start() >= 25 and len(text[m.start() : limit].split()) >= 4
                ]
                if pauses:
                    at = min(pauses, key=lambda point: abs(point - limit / 2))
                elif 0 < split < at:
                    at = split
            if at < 0:
                at = 82
        if at is None:
            if not final:
                break
            at = len(text)
        piece, text = text[:at].strip(), text[at:].lstrip()
        if piece:
            result.append(piece)
    return result, text


def speech_units(line):
    """Keep the requested emphasis on one phrase when splitting a long response."""
    if len(line.text) <= 88:
        return [line]
    parts, _ = phrases(line.text, final=True)
    active = next((i for i, s in enumerate(parts) if line.focus.casefold() in s.casefold()), 0)
    return [
        Line(part, line.head, line.expression, line.focus) if i == active else Line(part)
        for i, part in enumerate(parts)
    ]
