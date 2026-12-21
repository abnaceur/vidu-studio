"""The provider adapters must preserve call isolation and never return raw CLI output."""

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

from call.agent import AgentError, provider_env
from call.direction import SCHEMA
from call.profiles import Invalid
from call.providers import Claude, Providers, communicate
from call.workspace import Workspace

ANSWER = {"lines": [{"text": "Try the green door.", "head": "nod", "expression": "smile", "focus": "green"}]}


class ClaudeAdapter(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.agent = Claude("A private profile.")
        with patch("call.providers.shutil.which", return_value="/test/claude"):
            await self.agent.open()
        self.addAsyncCleanup(self.agent.close)

    async def test_restricted_call_and_history(self):
        with patch("call.providers.communicate", new_callable=AsyncMock) as cli:
            cli.return_value = 0, json.dumps({"structured_output": ANSWER}).encode()
            answer = [line async for line in self.agent.reply("Which door?")]
            self.assertEqual(answer[0].focus, "green")
            command = cli.await_args.args[0]
            self.assertIn("--restricted", command)
            self.assertIn("--strict-mcp-config", command)
            self.assertIn("--no-session-persistence", command)
            self.assertIn("--disable-slash-commands", command)
            self.assertEqual(command[command.index("--tools") + 1], "")
            self.assertEqual(json.loads(command[command.index("--json-schema") + 1]), SCHEMA)
            self.assertNotIn("private profile", str(command))
            self.assertNotIn("Which door", str(command))
            self.assertEqual(json.loads(cli.await_args.kwargs["stdin"])["previousTurns"], [])
            _ = [line async for line in self.agent.reply("Again?")]
            data = json.loads(cli.await_args.kwargs["stdin"])
            self.assertEqual(
                data["previousTurns"], [{"caller": "Which door?", "agent": "Try the green door."}]
            )
            self.assertEqual(data["currentCallerMessage"], "Again?")
        await self.agent.close()
        self.assertFalse(self.agent.history)
        self.assertFalse(self.agent.prompt.exists())

    async def test_failure_does_not_save_history_or_leak_output(self):
        with patch("call.providers.communicate", new_callable=AsyncMock) as cli:
            for result in (
                b'{"is_error":true,"result":"401 private-token"}',
                b"malformed private-token",
                b'{"structured_output":{"lines":[]}}',
                b'{"result":"not JSON"}',
            ):
                cli.return_value = 0, result
                with self.assertRaises(AgentError) as problem:
                    await anext(self.agent.reply("Question"))
                self.assertNotIn("private-token", str(problem.exception))
                self.assertFalse(self.agent.history)

    async def test_claude_does_not_replay_page_text_on_later_turns(self):
        turn = {"currentCallerMessage": "Where is it?", "referenceMaterial": [{"evidence": "Page text"}]}
        with patch("call.providers.communicate", new_callable=AsyncMock) as cli:
            cli.return_value = 0, json.dumps({"structured_output": ANSWER}).encode()
            _ = [line async for line in self.agent.reply(turn)]
            self.assertIn(b"Page text", cli.await_args.kwargs["stdin"])
            _ = [line async for line in self.agent.reply("Which colour?")]
            sent = cli.await_args.kwargs["stdin"]
            self.assertNotIn(b"Page text", sent)
            self.assertEqual(json.loads(sent)["previousTurns"][0]["caller"], "Where is it?")

    async def test_cancel_kills_pending_cli(self):
        started = asyncio.Event()

        async def blocked(*args):
            started.set()
            await asyncio.Event().wait()

        process = Mock(returncode=None, communicate=blocked, wait=AsyncMock())
        with patch(
            "call.providers.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process
        ):
            task = asyncio.create_task(communicate(["claude"], cwd=".", max_wait=60))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            process.kill.assert_called_once()
            process.wait.assert_awaited_once()

    def test_no_accidental_key_or_runtime_inheritance(self):
        with patch.dict(
            os.environ,
            {
                "VIDU_API_KEY": "key",
                "ANTHROPIC_API_KEY": "other",
                "PYTHONPATH": "GPU",
                "LD_LIBRARY_PATH": "GPU",
                "DISPLAY": ":1",
            },
        ):
            env = provider_env()
            for key in ("VIDU_API_KEY", "ANTHROPIC_API_KEY", "PYTHONPATH", "LD_LIBRARY_PATH", "DISPLAY"):
                self.assertNotIn(key, env)
            self.assertEqual(provider_env(browser=True)["DISPLAY"], ":1")


class ProviderConnections(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.work = Workspace()
        self.addCleanup(self.work.close)
        self.providers = Providers(self.work)
        self.addAsyncCleanup(self.providers.close)

    async def test_login_uses_fixed_commands_and_disconnect_keeps_account(self):
        with (
            patch("call.providers.shutil.which", return_value="/test/claude"),
            patch("call.providers.communicate", new_callable=AsyncMock) as cli,
        ):
            cli.side_effect = [(1, None), (0, None), (0, None)]
            await self.providers.change("claude", True)
            await self.providers.logins["claude"]
            self.assertTrue((await self.providers.status("claude"))["connected"])
            await self.providers.change("claude", False)
            status = await self.providers.status("claude")
            self.assertTrue(status["signedIn"])
            self.assertFalse(status["connected"])
            self.assertEqual(
                [call.args[0] for call in cli.await_args_list],
                [
                    ["/test/claude", "auth", "status"],
                    ["/test/claude", "auth", "login"],
                    ["/test/claude", "auth", "status"],
                ],
            )
            self.assertTrue(cli.await_args_list[1].kwargs["browser"])

    async def test_unavailable_provider_never_falls_back(self):
        with patch("call.providers.shutil.which", return_value=None):
            for name in ("codex", "claude"):
                status = await self.providers.status(name)
                self.assertFalse(status["connected"])
                with self.assertRaises(Invalid):
                    await self.providers.change(name, True)
            with patch("call.providers.make_agent") as writer:
                with self.assertRaises(Invalid):
                    await self.providers.draft({"setup": "codex", "brief": "Write a guide"})
                writer.assert_not_called()

    async def test_invalid_setup_cannot_send_another_prompt(self):
        with patch("call.providers.make_agent") as writer:
            for name in ("claude", "none", None):
                with self.assertRaises(Invalid):
                    await self.providers.draft({"setup": name, "brief": "Wrong provider"})
            writer.assert_not_called()
