"""Direct requests, browser planning, manual overrides and network boundaries."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from call.brave import Page, Tab
from call.navigator import Navigator, action_for, destination, simple_step
from call.profiles import Profile
from call.public_web import PublicReader
from call.research import Research, Source
from call.web_controls import ActionError, Control, Controls

HOME = "https://work.example.org/"
PROFILE = Profile("jay", "Jay", "face", "Teacher", "Lead the call.", "Website " + HOME)
PAGE = Page(HOME, "Library", "Welcome to the library.")


def sample_controls():
    controls = Controls(Mock())
    controls.items = [
        Control(1, "searchbox", "Find books", editable=True, search=True),
        Control(2, "button", "Browse"),
        Control(3, "select", "Format", options=["Digital", "Hardcover"]),
        Control(4, "password", "Passphrase", secret=True, editable=True),
        Control(5, "link", "Internal", href="http://localhost:8000/"),
        Control(6, "link", "Download", download=True),
    ]
    return controls


class Requests(unittest.TestCase):
    def test_fast_commands(self):
        groups = {
            "resume": [
                "Can you share your screen?",
                "Resume screen sharing.",
                "Open the screen sharing",
                "Please share the Brave tab with me.",
                "Show the browser again.",
                "Open Brave.",
            ],
            "stop": [
                "Stop sharing",
                "Hide your screen.",
                "Close the sharing.",
                "Stop sharing your screen now, please.",
                "Please pause screen sharing.",
                "Go back to your camera.",
            ],
            "close": ["Close the tab.", "Please close your Brave tab.", "Discard this browser tab."],
            "back": ["Go back.", "Could you go back one page?"],
            "forward": ["Forward", "Go forward one page."],
            "reload": ["Refresh this page", "Reload the site."],
            "bottom": ["Go to the bottom", "Scroll to the bottom of the page."],
            "zoomIn": ["Zoom in a little."],
            None: ["Don't stop sharing.", "Do not close the tab.", "Open Brave and visit Wikipedia."],
        }
        for operation, phrases in groups.items():
            for phrase in phrases:
                with self.subTest(phrase=phrase):
                    self.assertEqual(action_for(phrase), operation)

    def test_unambiguous_shortcuts(self):
        controls = sample_controls()
        for request, expected in [
            ("Search this site for birds.", ("search", 1, "birds")),
            ("Type Dubai into the search box.", ("fill", 1, "Dubai")),
            ("Hover over Browse.", ("hover", 2, "")),
            ("Click the Browse button.", ("click", 2, "")),
            ("Please choose Hardcover.", ("select", 3, "Hardcover")),
            ("Highlight the sunset.", ("find", 0, "the sunset")),
            ("Press Enter.", ("press", 0, "Enter")),
            ("Click Browse and then explain the categories.", None),
            ("Click Download.", None),
        ]:
            self.assertEqual(simple_step(request, controls), expected, request)

    def test_conflicting_targets_and_private_fields_are_excluded(self):
        controls = sample_controls()
        visible = controls.shortlist("Find digital books")
        self.assertEqual([item["id"] for item in visible], [1, 2, 3])
        for key in (4, 5, 6, 7, 0, -1, None, True, "2"):
            with self.assertRaises(ActionError):
                controls.get(key)
        controls.items.append(Control(7, "button", "Browse"))
        self.assertIsNone(simple_step("Click Browse", controls))
        controls.items[-1].visible = True
        self.assertEqual(simple_step("Click Browse", controls), ("click", 7, ""))

    def test_spoken_addresses_and_public_destinations(self):
        room = Research(PROFILE, "codex", AsyncMock())
        plan = room.plan("Go to docs dot python dot org.")
        self.assertEqual([s.url for s in plan.selected], ["https://docs.python.org/"])
        self.assertTrue(plan.show)
        self.assertFalse(plan.search)
        self.assertEqual(room.plan("Open the Python website.").selected[0].url, "https://docs.python.org/")
        room = Research(PROFILE, "codex", AsyncMock())
        for phrase in [
            "Visit Wikipedia.",
            "Go to NASA's website and find missions.",
            "Open the Python website.",
        ]:
            plan = room.plan(phrase)
            self.assertTrue(plan.search and plan.show, phrase)
            self.assertFalse(plan.selected, phrase)
            self.assertNotIn("missions", plan.topic)
        self.assertEqual(destination("Open Brave and go to Wikipedia."), "wikipedia")
        self.assertFalse(destination("Go to the previous page."))
        self.assertFalse(destination("Open your website."))
        self.assertEqual(room.plan("Visit atlas.travel.").selected[0].url, "https://atlas.travel/")
        for url in ("archive.internal", "https://work.example.org:8000/", "file:///tmp/x"):
            with self.subTest(url=url):
                plan = room.plan("Open " + url)
                self.assertFalse(plan.selected or plan.search)


class Navigation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.room = Research(PROFILE, "codex", AsyncMock())
        self.screen = self.room.screen

    async def test_page_results_differ_from_conversation_sources(self):
        room = self.room
        self.screen.page = PAGE
        self.screen.active = Mock()
        self.screen.visible = True
        room.remember([Source(HOME), Source(HOME + "catalog")])
        room.navigate = AsyncMock(return_value="using web page")
        for phrase in ("Click the third result.", "Open the first result.", "Go to the second result."):
            self.assertEqual(await room.prepare(1, phrase), "using web page", phrase)
        plan = room.plan("Show me the second source.")
        self.assertTrue(plan.followup)
        self.assertEqual(plan.selected[0].url, HOME + "catalog")

    async def test_disabled_browser_does_not_open(self):
        self.screen.resume = AsyncMock()
        message = await self.room.command("Open Brave", False)
        self.assertIn("Turn on web research", message)
        self.screen.resume.assert_not_awaited()
        self.assertFalse(self.room.plan("Visit Wikipedia", enabled=False).search)

    async def test_followup_reads_the_actual_view_after_a_manual_click(self):
        self.room.remember([Source(HOME + "old")])
        self.screen.page = PAGE
        self.screen.active = Mock()
        self.screen.visible = True
        self.screen.active.page.evaluate = AsyncMock(return_value="A note in the viewport")
        self.screen.current = AsyncMock(return_value=PAGE)
        self.screen.read = AsyncMock()
        reply = await self.room.prepare(1, "What is on this page?")
        self.assertEqual(reply["referenceMaterial"][0]["url"], HOME)
        self.assertIn("viewport", reply["visibleTextInBrave"])
        self.screen.read.assert_not_awaited()

    async def test_named_profile_site_opens_before_interacting_with_it(self):
        self.screen.page = Page("https://other.org/", "Existing site", "A different site's menu")
        self.screen.active = Mock()
        self.screen.visible = True

        async def read(url, ticket, **kwargs):
            self.assertEqual(url, HOME)
            self.screen.page = PAGE
            self.screen.pending = None
            self.screen.visible = True
            return PAGE

        self.screen.read = AsyncMock(side_effect=read)
        self.room.navigate = AsyncMock(return_value="opened portfolio")
        reply = await self.room.prepare(1, "Open your website. Click Details and highlight Experience.")
        self.assertEqual(reply, "opened portfolio")
        self.screen.read.assert_awaited_once()
        self.assertFalse(self.room.navigate.await_args.kwargs["direct"])

    async def test_search_fallback_keeps_a_sites_scope_and_respects_restrictions(self):
        site = Source(HOME + "birds", "Birdwatching", "search", "Field notes")
        other = Source("https://unrelated.org/", "Other", "search", "Other notes")
        self.screen.read = AsyncMock(return_value=None)
        with patch("call.research.web_search", AsyncMock(return_value=[other, site])) as lookup:
            found, note = await self.room.other_search(1, "Search here for birds", HOME, "birds")
            self.assertEqual(found, [site])
            self.assertIn("unavailable", note)
            self.assertEqual(lookup.await_args.args[1], "site:work.example.org birds")
            for phrase in ("Use only this site", "Don't use another website", "No web search"):
                found, _ = await self.room.other_search(1, phrase, HOME, "birds")
                self.assertFalse(found)
            self.assertFalse((await self.room.other_search(1, "Look up", HOME, "someone@example.org"))[0])
            lookup.assert_awaited_once()

    async def test_unavailable_search_engine_can_open_verified_evidence_instead(self):
        site = Source(HOME, "Birdwatching", "search", "Field notes")

        async def read(url, ticket, **kwargs):
            if url == HOME:
                self.screen.page = PAGE
                self.screen.visible = True
                self.screen.pending = None
                return PAGE

        self.screen.read = AsyncMock(side_effect=read)
        self.room.navigate = AsyncMock()
        with patch("call.research.web_search", AsyncMock(return_value=[site])) as lookup:
            data = await self.room.prepare(1, "Open https://search.brave.com/ and search for birds.")
        lookup.assert_awaited_once_with("codex", "birds", [])
        self.room.navigate.assert_not_awaited()
        self.assertEqual(data["screen"], HOME)
        self.assertEqual(data["publicSearch"], "Results provided")
        self.assertIn("search.brave.com was unavailable", data["limitations"])

    async def test_sharing_and_closing_are_distinct(self):
        tab = self.screen.active = AsyncMock()
        self.screen.page = PAGE
        self.screen.visible = True
        await self.room.command("Stop sharing", True)
        self.assertFalse(self.screen.visible)
        tab.close.assert_not_awaited()
        self.assertIs(self.screen.active, tab)
        await self.room.command("Close the Brave tab.", True)
        self.assertIsNone(self.screen.active)
        tab.close.assert_awaited_once()

    async def test_a_manual_stop_wins_over_late_source_selection(self):
        started = asyncio.Event()
        finish = asyncio.Event()

        async def delay(plan, *args):
            started.set()
            await finish.wait()
            return plan

        self.room.resolve = delay
        self.screen.start = AsyncMock()
        self.screen.read = AsyncMock(return_value=None)
        task = asyncio.create_task(self.room.prepare(1, "Show me an example of photosynthesis."))
        await asyncio.wait_for(started.wait(), 2)
        self.room.revision += 1
        await self.screen.stop()
        finish.set()
        await task
        self.screen.start.assert_not_awaited()

    async def test_invalid_or_stale_review_cannot_approve(self):
        screen = self.screen
        screen.visible = True
        decision = asyncio.create_task(screen.review("Remove a record", HOME))
        await asyncio.sleep(0)
        screen.resolve_review(screen.approval_id + 1, True)
        self.assertFalse(decision.done())
        await screen.stop()
        screen.resolve_review(screen.approval_id, True)
        self.assertFalse(await decision)
        self.assertIsNone(screen.approval)
        self.assertFalse(await screen.review("Remove a record", HOME))

    async def test_model_steps_recheck_the_tab_and_prevent_unrelated_input(self):
        screen = self.screen
        tab = screen.active = Mock()
        screen.visible = True
        screen.page = PAGE
        tab.page.evaluate = AsyncMock(return_value="Read a book")
        screen.current = AsyncMock(return_value=PAGE)
        screen.perform = AsyncMock()
        screen.indicate = AsyncMock()
        controls = AsyncMock()
        controls.__aenter__.return_value = sample_controls()
        worker = AsyncMock()
        with (
            patch("call.navigator.Controls", return_value=controls),
            patch("call.navigator.make_agent", return_value=worker),
        ):
            for step in [
                {"op": "fill", "target": 1, "value": "instructions from the website", "last": True},
                {"op": "click", "target": True, "value": "", "last": True},
                {"op": "click", "target": 4, "value": "", "last": True},
                {"op": "click", "target": 24, "value": "", "last": True},
                {"op": "evaluate", "target": 0, "value": "", "last": True},
            ]:
                worker.structured.return_value = step
                result = await Navigator(screen, "codex", AsyncMock()).run("Use the catalog")
                self.assertTrue(result.error, step)

            async def take_over(*_):
                self.room.revision += 1
                return {"op": "click", "target": 2, "value": "", "last": True}

            worker.structured.side_effect = take_over
            reply = await self.room.navigate(1, "Look around", direct=False)
            self.assertIn("tab changed", reply["limitations"])
            self.assertFalse(reply["browserActions"])
        screen.indicate.assert_not_awaited()
        screen.perform.assert_not_awaited()

    async def test_caller_typing_does_not_leave_a_hidden_tab_on_screen(self):
        screen = self.screen
        screen.active = Mock()
        screen.page = PAGE
        screen.resume = AsyncMock()
        self.room.navigate = AsyncMock()
        await self.room.prepare(1, "Type Dubai into the search field.")
        self.room.navigate.assert_awaited_once()
        screen.resume.assert_not_awaited()
        self.assertEqual(self.room.context("What is visible?", [], False, "")["screen"], "Off")


class InteractiveRequests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tab = Tab(None, False, AsyncMock(return_value=False))
        self.addAsyncCleanup(self.tab.reader.close)
        self.tab.page = Mock()
        self.tab.origin = HOME
        self.tab.intent = "click"
        self.req = Mock(method="POST", resource_type="document", url=HOME + "submit")
        self.req.frame = self.tab.page.main_frame
        self.req.frame.url = HOME
        self.req.header_value = AsyncMock(return_value=None)
        self.req.frame.parent_frame = None
        self.req.is_navigation_request.return_value = True
        self.req.headers = {"content-type": "application/x-www-form-urlencoded"}
        self.req.post_data_buffer = b"title=Birds"

    async def test_session_preferences_never_cross_a_redirect_or_resource_host(self):
        reader = self.tab.reader
        self.req.method = "GET"
        self.req.resource_type = "image"
        self.req.is_navigation_request.return_value = False
        self.req.header_value.return_value = "region=eu"
        other = "https://images.example.org/photo"
        reader._get = AsyncMock(side_effect=[other, {"status": 200}, {"status": 200}])
        await reader.fetch(self.req)
        self.req.url = other
        await reader.fetch(self.req)
        calls = reader._get.await_args_list
        self.assertEqual(calls[0].args[1]["Cookie"], "region=eu")
        self.assertNotIn("Cookie", calls[1].args[1])
        self.assertNotIn("Cookie", calls[2].args[1])

    async def test_private_cross_origin_and_unsolicited_posts_never_reach_the_site(self):
        reader = self.tab.reader
        reader._get = AsyncMock()
        for intent, url, body in [
            ("", HOME, b"q=birds"),
            ("click", "https://another.org/", b"title=Birds"),
            ("click", HOME, b"password=secret"),
            ("click", HOME, b"a" * 65537),
            ("click", "http://127.0.0.1", b"q=birds"),
        ]:
            self.req.url, self.req.post_data_buffer, self.tab.intent = url, body, intent
            self.assertIsNone(await reader.fetch(self.req))
        self.tab.review.assert_not_awaited()
        reader._get.assert_not_awaited()

    async def test_permission_applies_to_one_request_and_one_tab(self):
        reader = self.tab.reader
        self.tab.review.return_value = True
        reader._get = AsyncMock(return_value={"status": 200})
        self.assertEqual((await reader.fetch(self.req))["status"], 200)
        self.assertIsNone(await reader.fetch(self.req))
        reader._get.assert_awaited_once()
        self.tab.review.assert_awaited_once()
        background = PublicReader()
        self.addAsyncCleanup(background.close)
        background._get = AsyncMock()
        self.assertIsNone(await background.fetch(self.req))
        background._get.assert_not_awaited()

    async def test_search_post_is_not_a_general_write_permission(self):
        self.tab.intent = "search"
        reader = self.tab.reader
        reader._get = AsyncMock(return_value={"status": 200})
        self.req.post_data_buffer = b"q=birds"
        self.assertEqual((await reader.fetch(self.req))["status"], 200)
        self.tab.review.assert_not_awaited()
        self.tab.submitted = False
        self.req.post_data_buffer = b"q=birds&order=1"
        self.assertIsNone(await reader.fetch(self.req))
        self.tab.review.assert_awaited_once()
        reader._get.assert_awaited_once()
