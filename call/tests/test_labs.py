"""Offline scope, approval and controller tests. No network or playbook is needed."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, mock_open, patch

from call import lab_remote as helper
from call.labs import LABS, Controller, LabError, Manager, Target, intent, remote, report


class Scopes(unittest.TestCase):
    def test_speech_and_text(self):
        all_labs = Target(LABS)
        some = Target(("lab1", "lab3"))
        row = Target(("lab1",), row=2)
        seat = Target(("lab1",), "lab1r2s5")
        for text, action, expected in [
            ("How many machines are reachable in each lab?", "ansible", all_labs),
            ("In percentage, how many machines are not reachable?", "ansible", all_labs),
            ("What percentage of computers are offline?", "ansible", all_labs),
            ("What percentage of machines aren’t reachable?", "ansible", all_labs),
            ("How much percent of our machines can't be reached?", "ansible", all_labs),
            ("Of all machines, how many are unreachable in percentage?", "ansible", all_labs),
            ("Which lab has the highest percentage of unreachable machines?", "ansible", all_labs),
            ("Check if lab 1 row 2 is reachable", "ansible", row),
            ("What percentage of machines in lab 1 row 2 are not reachable?", "ansible", row),
            ("Which machines are unreachable in lab 1?", "ansible", Target(("lab1",))),
            ("Show the machine inventory by lab", "inventory", all_labs),
            ("Restart all the labs please", "preview", all_labs),
            ("reboot every lab", "preview", all_labs),
            ("Can you restart the computers in lab 1 and lab 3?", "preview", some),
            ("Please restart labs one, three", "preview", some),
            ("Restart lab 1 row 2", "preview", row),
            ("Flash, reboot lab1r2", "preview", row),
            ("Restart the computers in row two of lab one", "preview", row),
            ("Can you shut down lab number one, row number two?", "preview_shutdown", row),
            ("Shutdown lab1r2", "preview_shutdown", row),
            ("Shut down row 2 in lab 1", "preview_shutdown", row),
            ("Power off lab #1 row #2 please", "preview_shutdown", row),
            ("Check lab 1 row 2", "ansible", row),
            ("Check row 2 in lab 1", "ansible", row),
            ("Show inventory for lab1r2", "inventory", row),
            ("Flash, restart lab1r2s5", "preview", seat),
            ("Restart lab one, row two, seat five", "preview", seat),
            ("Check lab 1 row 2 machine 5", "ansible", seat),
            ("restart status", "job", None),
            ("shut down status", "shutdown_job", None),
            ("create an exam", "exam", None),
            ("Tell me about yourself", None, None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(intent(text), (action, expected))

    def test_discussion_does_not_start_a_lab_check_or_request_approval(self):
        for text in (
            "How do computers work?",
            "How do I prepare for an exam?",
            "Write a practice exam on fractions",
            "Explain SSH and Ansible",
            "What is the difference between restart and shutdown?",
            "Is it safe to restart a computer?",
            "How can I shut down lab 1 row 2?",
            "Can you confirm that 9 is a square number?",
            "Tell me about your lab manager role",
            "What does unreachable mean?",
            "Which machines are used in a physics lab?",
            "If 2 of 8 machines are offline, what percentage is that?",
            "Check my essay about lab work",
            "What percentage of students are offline?",
            "Compare two machines for running a physics simulation",
            "What is the best computer for machine learning?",
        ):
            with self.subTest(text=text):
                self.assertEqual(intent(text), (None, None))

    def test_no_implicit_widening(self):
        for text in (
            "restart 1",
            "restart lab 1 row",
            "restart lab 1 row 2 seat",
            "restart lab 1 row 2 seat 0",
            "restart the machine in lab 1 row 2",
            "restart lab1r2s",
            "restart row 2",
            "shutdown row 2",
            "shutdown lab 1",
            "shutdown lab1r2s5",
            "shutdown all labs",
            "shutdown labs 1 and 2",
            "shutdown lab 1 row 0",
            "shut down lab 2 row -1",
            "shutdown lab1r100",
            "shutdown lab 2 row 3 and row 4",
            "shut down lab 1 row 2 except seat 1",
            "restart lab 1 row 2 and shutdown lab 2 row 1",
            "do not shut down lab 1 row 2",
            "restart lab1r3s0",
            "restart lab 4",
            "restart lab 1 except lab1r1s1",
            "restart lab 1; shutdown now",
            "restart one machine in lab 2",
            "restart the machine in lab 1",
            "restart selected labs",
            "reboot lab 1 2",
            "restart lab 2 or lab 3",
            "don't reboot all labs",
            "restart all labs tomorrow",
            "restart lab 1 && whoami",
        ):
            with self.subTest(text=text):
                self.assertIsNone(intent(text)[1])

    def test_row_reference_keeps_the_same_scope(self):
        row = Target(("lab2",), row=3)
        self.assertEqual(intent("shut down that row", row), ("preview_shutdown", row))
        self.assertEqual(intent("restart it", row), ("preview", row))
        self.assertIsNone(intent("restart that lab", row)[1])
        self.assertEqual(intent("What percentage of machines are offline?", row), ("ansible", Target(LABS)))
        for previous in (None, Target(LABS), Target(("lab2",)), Target(("lab2",), "lab2r3s1")):
            self.assertIsNone(intent("shutdown it", previous)[1])
            self.assertIsNone(intent("restart that row", previous)[1])

    def test_row_target_validation(self):
        for row in (False, True, 0, -1, 100, "1", 1.0):
            with self.subTest(row=row), self.assertRaises(ValueError):
                Target(("lab1",), row=row)
        with self.assertRaises(ValueError):
            Target(LABS, row=1)
        with self.assertRaises(ValueError):
            Target(("lab1",), "lab1r1s1", row=1)

    def test_distinguish_failures(self):
        hosts = ["lab1r1s1", "lab1r1s2", "lab3r1s3"]
        text, card = report(
            Target(("lab1", "lab3")), dict(hosts=hosts, reachable=hosts[:1], failed=hosts[2:]), "ansible"
        )
        self.assertIn("1 of 3", text)
        self.assertEqual(card["rows"][0]["missing"], hosts[1:2])
        self.assertEqual(card["rows"][1]["failed"], hosts[2:])


class Requests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run = AsyncMock(return_value=dict(hosts=["lab1r1s1"], digest="a" * 64))
        self.ctrl = Controller(self.run)
        self.manager = Manager(self.ctrl)
        self.show = AsyncMock()

    async def ask(self, message):
        return await self.manager.answer(message, self.show)

    async def preview(self):
        text = await self.ask("restart lab1r1s1")
        self.assertEqual(self.show.call_args.kwargs["kind"], "preview")
        code = self.manager.pending.code
        self.assertNotIn(code, text)
        return "confirm restart " + code

    async def test_confirm_once(self):
        with patch("call.labs.secrets.randbelow", return_value=234):
            await self.preview()
        self.run.return_value = dict(hosts=["lab1r1s1"], confirmed=["lab1r1s1"])
        self.assertIn("1 of 1", await self.ask("confirm restart one two three four"))
        self.run.assert_awaited_with("restart", Target(("lab1",), "lab1r1s1"), "a" * 64)
        self.assertIn("invalid", await self.ask("confirm restart 1234"))
        self.assertIn("1 of 1", await self.ask("restart status"))
        self.assertEqual(self.run.await_count, 2)

    async def test_confirmation_bound_to_call_and_preview(self):
        for reply in ["cancel", "yes", "confirm restart 0000", "Hello", "stop", "create an exam"]:
            code = await self.preview()
            other = Manager(self.ctrl)
            self.assertIn("invalid", await other.answer(code, self.show))
            await self.ask(reply)
            self.assertIn("invalid", await self.ask(code))
        code = await self.preview()
        self.manager.pending = replace(self.manager.pending, expires=0)
        self.assertIn("expired", await self.ask(code))
        self.assertTrue(all(call.args[0] == "preview" for call in self.run.await_args_list))

    async def test_voice_transcript_punctuation(self):
        with patch("call.labs.secrets.randbelow", return_value=234):
            await self.preview()
        self.run.return_value = dict(hosts=["lab1r1s1"], confirmed=["lab1r1s1"])
        self.assertIn("1 of 1", await self.ask("Confirm, restart one, two, three, four."))

    async def test_conversation_invalidates_a_preview(self):
        self.assertIsNone(await self.ask("No"))
        await self.ask("Shutdown lab 1 row 1")
        code = self.manager.pending.code
        self.assertIsNone(await self.ask("What happens during a shutdown?"))
        self.assertIn("invalid", await self.ask("confirm shutdown " + code))
        self.assertIn("explain", await self.ask("Wipe all machines in lab 2"))
        self.run.assert_awaited_once()

    async def test_percentage_uses_total_machines_and_separates_failed_checks(self):
        hosts = ["lab1r1s1", "lab1r1s2", "lab1r1s3", "lab2r1s1", "lab3r1s1"]
        self.run.return_value = dict(hosts=hosts, reachable=hosts[:2], failed=hosts[-1:])
        answer = await self.ask("In percentage, how many machines are not reachable?")
        self.assertIn("2 of 5", answer)
        self.assertIn("40%", answer)
        self.assertIn("failed separately", answer)
        card = self.show.call_args.kwargs
        self.assertEqual(card["metric"], "unreachable")
        self.assertEqual([r["percent"] for r in card["rows"]], ["33.33%", "100%", "0%"])
        self.assertIsNone(self.manager.previous)
        self.assertIn("40%", await self.ask("And as a percentage?"))
        self.assertIn("33.33%", await self.ask("What percentage of machines in lab one are unreachable?"))
        self.assertIn("100%", await self.ask("What about lab 2?"))
        self.assertIn("0%", await self.ask("And lab 3?"))
        self.assertIn("40%", await self.ask("What about all labs?"))
        self.assertIsNone(self.manager.previous)
        self.run.assert_awaited_once_with("ansible", Target(LABS))

    async def test_percent_followups_are_scoped_to_call_row_and_time(self):
        hosts = ["lab1r1s1", "lab1r1s2", "lab1r1s3"]
        self.run.return_value = dict(hosts=hosts, reachable=hosts[:2], failed=[])
        await self.ask("Check lab 1 row 1")
        self.assertIn("33.33%", await self.ask("In percentage, how many machines are not reachable?"))
        self.assertIn("66.67%", await self.ask("What percentage are reachable?"))
        self.run.assert_awaited_once_with("ansible", Target(("lab1",), row=1))
        other = Manager(self.ctrl)
        self.assertIsNone(other.context_for("What if they were all online?"))
        self.assertIsNone(await self.ask("Why might they be unreachable?"))
        context = self.manager.context_for("Why might they be unreachable?")
        self.assertEqual(context["lastLabCheck"]["counts"][0]["unreachable"], 1)
        self.assertNotIn("lab1r1s", json.dumps(context))
        self.assertIsNone(self.manager.context_for("What is a black hole?"))
        await self.ask("What percentage of machines are offline now?")
        self.assertEqual(self.run.await_count, 2)
        self.manager.check = replace(self.manager.check, when=0)
        await self.ask("What percentage of machines are offline in lab 1 row 1?")
        self.assertEqual(self.run.await_count, 3)
        self.assertIsNone(await self.ask("What if 2 machines come back online?"))

    async def test_refresh_repeats_the_metric_and_scope_with_new_counts(self):
        hosts = ["lab2r1s1", "lab2r1s2", "lab2r1s3"]
        self.run.return_value = dict(hosts=hosts, reachable=hosts[:2], failed=[])
        answer = await self.ask("What percentage of machines in lab 2 row 1 aren't reachable?")
        self.assertIn("33.33%", answer)
        self.run.return_value = dict(hosts=hosts, reachable=hosts, failed=[])
        answer = await self.ask("Can you check again?")
        self.assertIn("0 of 3", answer)
        self.assertIn("unreachable", answer)
        self.assertIn("0%", answer)
        self.assertIn("From the last check, 0 of 3", await self.ask("How many are not reachable?"))
        self.run.assert_awaited_with("ansible", Target(("lab2",), row=1))
        self.assertEqual(self.run.await_count, 2)

    async def test_comparisons_give_the_conversation_verified_lab_totals(self):
        hosts = ["lab1r1s1", "lab1r1s2", "lab2r1s1", "lab3r1s1"]
        self.run.return_value = dict(hosts=hosts, reachable=hosts[:1], failed=hosts[-1:])
        question = "Which lab has the highest percentage of unreachable machines?"
        self.assertIsNone(await self.ask(question))
        self.assertEqual(self.show.call_args.kwargs["metric"], "unreachable")
        self.assertIsNone(self.manager.previous)
        counts = self.manager.context_for(question)["lastLabCheck"]["counts"]
        self.assertEqual([row["total"] for row in counts], [2, 1, 1])
        self.assertEqual([row["unreachable"] for row in counts], [1, 1, 0])
        self.assertEqual([row["failed"] for row in counts], [0, 0, 1])
        self.assertIn("50%", await self.ask("What about lab 1?"))
        question = "Compare the percentage of unreachable machines by lab."
        self.assertIsNone(await self.ask(question))
        self.assertEqual(self.manager.context_for(question)["lastLabCheck"]["counts"], counts)
        self.run.assert_awaited_once_with("ansible", Target(LABS))

    async def test_followup(self):
        await self.ask("Restart selected labs")
        self.run.assert_not_called()
        await self.ask("lab 1 and lab 3")
        self.run.assert_awaited_once_with("preview", Target(("lab1", "lab3")))
        self.assertIn("No restart", await self.ask("Cancel"))

    async def test_shutdown_preview_and_partial_result(self):
        hosts = ["lab2r1s1", "lab2r1s2"]
        target = Target(("lab2",), row=1)
        self.run.return_value = dict(hosts=hosts, digest="b" * 64)
        with patch("call.labs.secrets.randbelow", return_value=234):
            text = await self.ask("Shut down lab two, row one")
        self.assertIn("Shut down 2 machines in lab 2, row 1", text)
        self.assertNotIn("1234", text)
        self.run.assert_awaited_once_with("preview_shutdown", target)
        self.show.assert_awaited_with(
            kind="preview",
            operation="shutdown",
            label="Lab 2, row 1",
            hosts=tuple(hosts),
            code="1234",
            ttl=120,
        )
        self.run.return_value = dict(hosts=hosts, confirmed=hosts[:1])
        self.assertIn("1 of 2 shutdown requests", await self.ask("confirm shut down one two three four"))
        self.run.assert_awaited_with("shutdown", target, "b" * 64)
        card = self.show.call_args.kwargs
        self.assertEqual(card["kind"], "shutdown")
        self.assertEqual(card["rows"][0]["missing"], hosts[1:])
        self.assertIn("invalid", await self.ask("confirm shutdown 1234"))
        self.assertIn("1 of 2", await self.ask("shutdown status"))
        self.assertIn("No restart", await self.ask("restart status"))
        self.assertEqual(self.run.await_count, 2)

    async def test_confirmation_is_action_specific(self):
        for action, wrong in (("shutdown", "restart"), ("restart", "shutdown")):
            await self.ask(f"{action} lab1r1")
            code = self.manager.pending.code
            self.assertIn("invalid", await self.ask(f"confirm {wrong} {code}"))
            self.assertIn("invalid", await self.ask(f"confirm {action} {code}"))
        self.assertEqual([c.args[0] for c in self.run.await_args_list], ["preview_shutdown", "preview"])

    async def test_shutdown_followup_and_cancellation(self):
        self.assertIn("one lab and one row", await self.ask("Shutdown all labs"))
        await self.ask("lab 1")
        self.run.assert_not_called()
        await self.ask("Shut down a row")
        await self.ask("lab 1 row 1")
        self.run.assert_awaited_once_with("preview_shutdown", Target(("lab1",), row=1))
        code = self.manager.pending.code
        self.assertIn("No shutdown", await self.ask("Cancel shutdown"))
        self.assertIn("invalid", await self.ask("confirm shutdown " + code))
        self.assertEqual(self.run.await_count, 1)

    @patch("call.labs.asyncio.create_subprocess_exec")
    async def test_inconsistent_results_cannot_produce_percentages(self, start):
        proc = start.return_value
        proc.returncode = 0
        for reachable, failed in [(["lab1r1s1"], ["lab1r1s1"]), (["lab1r1s1"] * 2, [])]:
            data = dict(hosts=["lab1r1s1"], reachable=reachable, failed=failed)
            proc.communicate.return_value = json.dumps(data).encode(), None
            with self.assertRaises(LabError):
                await remote("ansible", Target(("lab1",), row=1))

    @patch("call.labs.asyncio.create_subprocess_exec")
    async def test_remote_rejects_mixed_rows_and_labs(self, start):
        proc = start.return_value
        proc.returncode = 0
        for stray in ("lab1r10s1", "lab1r2s2", "lab2r1s1", "lab1r1s1"):
            data = {"hosts": ["lab1r1s1", stray], "digest": "a" * 64}
            proc.communicate.return_value = json.dumps(data).encode(), None
            with self.subTest(stray=stray), self.assertRaises(LabError):
                await remote("preview_shutdown", Target(("lab1",), row=1))

    async def test_interrupt_cannot_repeat_dispatch(self):
        code = await self.preview()
        other = Manager(self.ctrl)
        await other.answer("shutdown lab1r1", self.show)
        old = other.pending
        gate = asyncio.Event()

        async def delayed(*_):
            await gate.wait()
            raise LabError("No confirmed result")

        self.run.side_effect = delayed
        task = asyncio.create_task(self.ask(code))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIn("in progress", (await self.ctrl.dispatch(old))[0])
        gate.set()
        await self.ctrl.job
        self.assertIn("out of date", (await self.ctrl.dispatch(old))[0])
        self.assertIn("No confirmed result", await self.ask("Restart status"))
        self.assertEqual(self.run.await_count, 3)


class Remote(unittest.TestCase):
    def setUp(self):
        self.hosts = ["lab1r1s2", "lab1r1s10"]
        self.inventory = {
            "clusters": {"children": list(LABS)},
            "lab1": {"children": ["lab1r10", "lab1r1"]},
            "lab1r10": {"hosts": ["lab1r10s1"]},
            "lab1r1": {"hosts": self.hosts[::-1]},
            "_meta": {
                "hostvars": {
                    name: {"ansible_host": f"192.0.2.{index}"}
                    for index, name in enumerate([*self.hosts, "lab1r10s1"], 1)
                }
            },
        }

    def test_row_selection_matches_an_exact_inventory_group(self):
        self.assertEqual(list(helper.select(self.inventory, ["lab1"], "", 1)), self.hosts)
        self.assertEqual(list(helper.select(self.inventory, ["lab1"], "", 10)), ["lab1r10s1"])
        with self.assertRaises(LookupError):
            helper.select(self.inventory, ["lab1"], "", 11)
        self.inventory["lab1r1"]["hosts"] = []
        with self.assertRaises(LookupError):
            helper.select(self.inventory, ["lab1"], "", 1)

    @patch("call.lab_remote.os.chdir")
    @patch("call.lab_remote.inventory")
    @patch("call.lab_remote.run")
    def test_invalid_shutdown_cannot_reach_ansible(self, run, inventory, _):
        inventory.return_value = self.inventory
        base = dict(labs=["lab1"], machine="", row=1, approval="a" * 64)
        for action in ("preview_shutdown", "shutdown"):
            for change in (
                dict(row=None),
                dict(row=0),
                dict(row="1"),
                dict(labs=LABS),
                dict(machine="lab1r1s2"),
            ):
                with self.subTest(action=action, change=change), self.assertRaises(ValueError):
                    helper.dispatch({**base, **change, "action": action})
        with self.assertRaises(ValueError):
            helper.dispatch({**base, "approval": "", "action": "shutdown"})
        with self.assertRaises(ValueError):
            helper.run_plan({"lab1r1s1": "192.0.2.1", "lab1r10s1": "192.0.2.2"}, None, "shutdown")
        run.assert_not_called()

    @patch("call.lab_remote.os.chdir")
    @patch("call.lab_remote.inventory")
    @patch("call.lab_remote.run")
    def test_shutdown_uses_verified_row_and_fixed_playbook(self, run, inventory, _):
        inventory.return_value = self.inventory
        request = dict(labs=["lab1"], machine="", row=1)
        books = []

        def simulate(args, timeout=30):
            self.assertEqual(args[:3], ["ansible-playbook", "--limit", ",".join(self.hosts)])
            book = Path(args[3])
            self.assertEqual(book.read_bytes(), helper.SHUTDOWN_PLAYBOOK)
            self.assertIn(b"community.general.shutdown", helper.SHUTDOWN_PLAYBOOK)
            books.append(book)
            if args[4:] == ["--list-hosts"]:
                return Mock(stdout="  hosts (2):\n    lab1r1s10\n    lab1r1s2")
            self.assertEqual(args[4:], ["--forks", "16"])
            return Mock(
                stdout=(
                    "PLAY RECAP\nlab1r1s2 : ok=1 changed=1 unreachable=0 failed=0\n"
                    "lab1r1s10 : ok=0 changed=0 unreachable=1 failed=0"
                )
            )

        run.side_effect = simulate
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(helper, "PLAYBOOK", Path(temp) / "reboot.yml"),
        ):
            helper.PLAYBOOK.touch()
            preview = helper.dispatch(dict(action="preview_shutdown", **request))
            self.assertEqual(preview["hosts"], self.hosts)
            self.assertEqual(run.call_count, 1)
            self.assertFalse(books[0].exists())
            approved = dict(action="shutdown", approval=preview["digest"], **request)
            for change in (dict(action="restart"), dict(row=10)):
                self.assertEqual(helper.dispatch({**approved, **change}), {"error": "changed"})
            self.assertEqual(run.call_count, 1)
            with patch.object(helper.fcntl, "flock", side_effect=BlockingIOError):
                self.assertEqual(helper.dispatch(approved), {"error": "busy"})
            self.assertEqual(run.call_count, 2)
            self.assertEqual(helper.dispatch(approved), {"hosts": self.hosts, "confirmed": self.hosts[:1]})
            self.assertEqual(run.call_count, 4)
            self.assertEqual(books[-2], books[-1])
            self.assertFalse(any(book.exists() for book in books))

    def test_only_members_of_verified_lab_rows(self):
        data = {
            "clusters": {"children": list(LABS)},
            "ungrouped": {"hosts": ["other"]},
            "lab1": {"children": ["lab1r2"]},
            "lab1r2": {"hosts": ["lab1r2s1"]},
            "_meta": {"hostvars": {"lab1r2s1": {"ansible_host": "192.0.2.1"}}},
        }
        self.assertEqual(list(helper.select(data, ["lab1"], "")), ["lab1r2s1"])
        with self.assertRaises(LookupError):
            helper.select(data, ["lab1"], "lab1r2s2")
        data["lab1r2"]["hosts"].append("lab2r2s1")
        with self.assertRaises(ValueError):
            helper.select(data, ["lab1"], "")

    @patch("call.lab_remote.fcntl.flock")
    @patch("builtins.open", new_callable=mock_open)
    @patch("call.lab_remote.Path.read_bytes", return_value=b"fixture")
    @patch("call.lab_remote.run")
    def test_preflight_binds_exact_hosts_and_addresses(self, run, *_):
        hosts = {"lab1r1s2": "192.0.2.3"}
        plan = Mock(stdout="  hosts (1):\n      lab1r1s2\n")
        recap = Mock(stdout="PLAY RECAP\nlab1r1s2 : ok=1 changed=1 unreachable=0 failed=0")
        run.return_value = plan
        with self.assertRaises(ValueError):
            helper.run_plan(hosts, None)
        run.assert_not_called()
        with patch.object(helper, "PLAYBOOK_SHA", helper.hashlib.sha256(b"fixture").hexdigest()):
            data = helper.run_plan(hosts, None)
            self.assertEqual(run.call_args.args[0][-1], "--list-hosts")
            self.assertEqual(
                helper.run_plan({"lab1r1s2": "192.0.2.4"}, data["digest"]), {"error": "changed"}
            )
            self.assertEqual(run.call_count, 1)
            run.return_value = Mock(stdout="hosts (1):\nlab1r2s2")
            with self.assertRaises(ValueError):
                helper.run_plan(hosts, data["digest"])
            run.side_effect = [plan, recap]
            self.assertEqual(helper.run_plan(hosts, data["digest"])["confirmed"], list(hosts))
            self.assertEqual(
                run.call_args.args[0],
                ["ansible-playbook", "--limit", "lab1r1s2", "reboot.yml", "--forks", "16"],
            )
