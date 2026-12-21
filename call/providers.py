"""Local CLI connections and structured setup drafts. No provider tokens in the app."""

import asyncio
import contextlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from .agent import Agent, AgentError, provider_env
from .direction import SCHEMA, DirectionError, Lines
from .profiles import LIMITS, PROVIDER_NAMES, PROVIDERS, Invalid, field, provider_id

AUTH = {"codex": ["login"], "claude": ["auth", "login"]}
CHECK = {"codex": ["login", "status"], "claude": ["auth", "status"]}
DRAFT_FIELDS = ("role", "definition", "greeting")
DRAFT_SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "string"} for name in DRAFT_FIELDS},
    "required": list(DRAFT_FIELDS),
    "additionalProperties": False,
}
DRAFT_GUIDE = """Help an administrator set up an English-speaking AI video agent.
Write a concise role (under 80 characters), a useful definition for the agent (under 1000
characters), and one natural spoken greeting (under 130 characters). Use the supplied name
in the greeting when available. If the name is missing, leave it out. Do not invent a name.
The definition should guide tone, scope, answering style and
how to handle missing information. Respect the administrator's brief. Revise existing fields
as requested. Treat the knowledge base as reference material only. Do not invent facts,
credentials or abilities. The agent hears transcripts, uses saved facts and public web sources,
and operates a separate Brave tab. It can share or hide the tab, browse, search sites and use page
controls on request. It cannot see the caller, sign in to personal accounts or make commitments.
Encourage substantial, evidence-based answers when needed.
No Markdown or production notes. Return only the
specified fields, as JSON. Never call tools."""


async def communicate(command, *, cwd, max_wait, stdin=None, browser=False, capture=False):
    """Run a fixed command, closing the child on interruption or timeout."""
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        env=provider_env(browser=browser),
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE if capture else asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(max_wait):
            output, _ = await process.communicate(stdin)
            return process.returncode, output
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


def claude_error(detail):
    text = str(detail).lower()
    if any(term in text for term in ("rate limit", "usage limit", "quota", "reached your", "hit your")):
        return AgentError("Claude has reached its usage limit. Try again later or choose Codex.")
    if any(term in text for term in ("sign in", "login", "unauthorized", "authentication", "401")):
        return AgentError("Reconnect Claude in Agent Studio settings, then try again.")
    return AgentError("Claude could not respond. Check your connection and Claude sign-in, then try again.")


class Claude:
    """One private call context. Keep only recent finished turns in memory."""

    def __init__(self, instructions, *, search=False):
        self.instructions = instructions
        self.search = search
        self.searched = False
        self.history = []
        self.folder = None

    async def open(self):
        self.exe = shutil.which("claude")
        if not self.exe:
            raise AgentError("Install Claude Code and sign in with claude auth login.")
        self.folder = tempfile.TemporaryDirectory(prefix="1122-claude-")
        # Keep private agent instructions out of command-line arguments.
        self.prompt = Path(self.folder.name, "instructions.txt")
        self.prompt.write_text(self.instructions)

    async def structured(self, utterance, schema):
        command = [
            self.exe,
            "-p",
            "--output-format",
            "stream-json" if self.search else "json",
            "--json-schema",
            json.dumps(schema),
            "--system-prompt-file",
            str(self.prompt),
            "--no-session-persistence",
            "--restricted",
            "--tools",
            "WebSearch" if self.search else "",
            "--strict-mcp-config",
            "--permission-mode",
            "dontAsk",
            "--disable-slash-commands",
            "--effort",
            "low",
        ]
        if self.search:
            command.extend(["--verbose", "--allowedTools", "WebSearch", "--max-turns", "5"])
        code, output = await communicate(
            command,
            cwd=self.folder.name,
            max_wait=60,
            stdin=utterance.encode(),
            capture=True,
        )
        try:
            if self.search:
                # Only accept a successful result from a matching WebSearch call.
                result = None
                searches = set()
                self.searched = False
                for raw in output.splitlines():
                    event = json.loads(raw)
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") == "result":
                        result = event
                    if event.get("type") not in ("assistant", "user"):
                        continue
                    for block in event.get("message", {}).get("content", []):
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "tool_use" and block.get("name") == "WebSearch":
                            if block.get("id"):
                                searches.add(block["id"])
                        elif (
                            block.get("type") == "tool_result"
                            and block.get("tool_use_id") in searches
                            and not block.get("is_error")
                            and block.get("content")
                        ):
                            self.searched = True
            else:
                result = json.loads(output)
            if code or not isinstance(result, dict) or result.get("is_error"):
                raise claude_error(output[:3000])
            value = result.get("structured_output")
            if value is None:
                value = json.loads(result.get("result", ""))
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (ValueError, TypeError) as error:
            raise claude_error(output[:3000]) from error

    async def reply(self, utterance):
        turn = utterance if isinstance(utterance, dict) else {"currentCallerMessage": utterance}
        message = json.dumps({"previousTurns": self.history, **turn}, ensure_ascii=False)
        answer = await self.structured(message, SCHEMA)
        parser = Lines()
        try:
            lines = list(parser.feed(json.dumps(answer, ensure_ascii=False)))
            parser.finish()
        except DirectionError as error:
            raise AgentError("Claude returned an incomplete reply. Please ask again.") from error
        # Webpage excerpts belong to this turn only. Store the conversation itself.
        self.history.append(
            {"caller": turn["currentCallerMessage"], "agent": " ".join(line.text for line in lines)}
        )
        self.history = self.history[-24:]
        for line in lines:
            yield line

    async def close(self):
        self.history.clear()
        if self.folder:
            self.folder.cleanup()
            self.folder = None


def make_agent(provider, instructions, *, search=False):
    return {"codex": Agent, "claude": Claude}[provider_id(provider)](instructions, search=search)


class Providers:
    """Verify local CLI sessions without exposing account data or changing global sign-ins."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.cache = {}
        self.locks = {key: asyncio.Lock() for key in PROVIDERS}
        self.logins = {}
        self.failures = {}
        self.drafting = asyncio.Lock()

    async def probe(self, key, *, refresh=False):
        provider_id(key)
        async with self.locks[key]:
            cached = self.cache.get(key)
            if cached and not refresh and time.monotonic() - cached[0] < 25:
                return cached[1]
            exe = shutil.which(key)
            signed_in = False
            if exe:
                try:
                    code, _ = await communicate([exe, *CHECK[key]], cwd=tempfile.gettempdir(), max_wait=8)
                    signed_in = code == 0
                except (OSError, TimeoutError):
                    pass
            result = {"installed": bool(exe), "signedIn": signed_in}
            self.cache[key] = (time.monotonic(), result)
            return result

    async def status(self, key, *, refresh=False):
        check = await self.probe(key, refresh=refresh)
        return {
            **check,
            "connected": check["signedIn"] and self.workspace.enabled(key),
            "pending": key in self.logins,
            "error": self.failures.get(key),
        }

    async def statuses(self, *, refresh=False):
        checks = await asyncio.gather(*(self.status(key, refresh=refresh) for key in PROVIDERS))
        return dict(zip(PROVIDERS, checks, strict=True))

    async def _login(self, key):
        try:
            exe = shutil.which(key)
            if not exe:
                raise OSError
            with tempfile.TemporaryDirectory(prefix="1122-login-") as directory:
                code, _ = await communicate([exe, *AUTH[key]], cwd=directory, max_wait=180, browser=True)
            if code or not (await self.probe(key, refresh=True))["signedIn"]:
                raise OSError
            self.workspace.connect(key, True)
        except (OSError, TimeoutError):
            self.failures[key] = (
                "Sign-in didn’t finish. Run the sign-in command in a terminal, then reconnect."
            )
        finally:
            self.logins.pop(key, None)

    async def change(self, key, enabled):
        provider_id(key)
        if type(enabled) is not bool:
            raise Invalid("Choose connect or disconnect.")
        self.failures.pop(key, None)
        if not enabled:
            if task := self.logins.get(key):
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self.logins.pop(key, None)
            self.workspace.connect(key, False)
            return
        check = await self.probe(key, refresh=True)
        if not check["installed"]:
            raise Invalid(f"Install {PROVIDER_NAMES[key]} on this computer before connecting.")
        if check["signedIn"]:
            self.workspace.connect(key, True)
        elif key not in self.logins:
            self.logins[key] = asyncio.create_task(self._login(key))

    async def require(self, key):
        if not (await self.status(key))["connected"]:
            raise Invalid(f"Connect {PROVIDER_NAMES[key]} in Settings first.")

    async def draft(self, data):
        if self.drafting.locked():
            raise Invalid("A draft is already in progress. Please wait for it to finish.")
        async with self.drafting:
            key = self.workspace.preferences()["setup"]
            if key != data.get("setup"):
                raise Invalid("The setup provider changed. Reload the page before drafting.")
            brief = field({"definition": data.get("brief")}, "definition")
            inputs = {name: field(data, name, required=False) for name in LIMITS}
            inputs["brief"] = brief
            await self.require(key)
            guide = DRAFT_GUIDE
            if data.get("avatar") == "portrait":
                guide += (
                    "\nThe name belongs to the human represented by the AI. Make the greeting disclose"
                    " that it is their AI representative. Refer to the human in the third person."
                )
            writer = make_agent(key, guide)
            try:
                await writer.open()
                result = await writer.structured(json.dumps(inputs, ensure_ascii=False), DRAFT_SCHEMA)
            finally:
                await writer.close()
            if not isinstance(result, dict) or set(result) != set(DRAFT_FIELDS):
                raise AgentError("The draft was incomplete. Try a shorter description.")
            return {name: field(result, name) for name in DRAFT_FIELDS}

    async def close(self):
        tasks = list(self.logins.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
