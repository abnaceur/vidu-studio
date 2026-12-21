"""Offline contracts for web research, call privacy, source selection and long answers."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
from call.agent import Agent
from call.brave import Page, notes_html, relevant_heading
from call.direction import MAX_LINES, DirectionError, Lines
from call.profiles import Invalid, Profile, initial_profiles
from call.providers import Claude
from call.public_web import PublicReader, PublicResolver, links, public_address, public_url
from call.research import SEARCH_SCHEMA, Research, Source, action_for, excerpt, terms, web_search
from call.workspace import Workspace

SITE = "https://speaker.org/"
HUB = "https://github.com/sample"
REPO = HUB + "/reviews"
NOTES = f"""Professional website {SITE}
Public project on multilingual feedback, using Socket.IO. {REPO}
GitHub {HUB}
Private note for the conversation only."""
PROFILE = Profile("maya", "Maya", "face", "Software educator", "Explain the projects.", NOTES, sources=SITE)
OUTPUT = {"results": [{"url": SITE, "title": "Official page", "facts": "Applications begin in March."}]}


class WebBoundaries(unittest.IsolatedAsyncioTestCase):
    def test_extract_only_usable_links(self):
        self.assertEqual(
            list(
                links(
                    "Go to 1122.academy or [the guide](https://docs.python.org/3/). "
                    "Ask me@company.org. Try [this](https://example.com/a_(b))."
                )
            ),
            ["https://1122.academy/", "https://docs.python.org/3/", "https://example.com/a_(b)"],
        )
        self.assertEqual(public_url("http://EXAMPLE.org/page#first"), "https://example.org/page#first")
        for value in (
            "file:///tmp/abc",
            "javascript:alert(1)",
            "data:text/html,test",
            "https://user@domain.org/",
            "http://127.0.0.1:1122/",
            "https://localhost/",
            "https://admin.internal/",
            "https://printer.local/",
            "https://[::1]/",
            "https://0x7f000001/",
            "https://169.254.169.254",
            "https://private.lan/",
            "https://example.com:8080/",
            "https://example.com?access_token=foo",
            "https://example.com/?api_key=example",
            "https://example.org\\@public.com",
            "https://example.org/a\nb",
            "https://example.org/?X-Amz-Signature=private",
            "https://invalid.test/",
            "https://example.org/#token=abc",
        ):
            with self.subTest(value=value):
                self.assertFalse(public_url(value))

    def test_address_selection_blocks_non_public_routes(self):
        for address in (
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.2.1",
            "169.254.169.254",
            "0.0.0.0",
            "100.64.1.5",
            "239.1.2.3",
            "::",
            "::1",
            "fe80::2",
            "fc00::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "64:ff9b::7f00:1",
        ):
            self.assertFalse(public_address(address), address)
        for address in ("1.1.1.1", "2606:4700:4700::1111"):
            self.assertTrue(public_address(address))

    async def test_resolved_addresses_checked_on_actual_connection(self):
        resolver = PublicResolver()
        self.addAsyncCleanup(resolver.close)
        with patch.object(aiohttp.ThreadedResolver, "resolve", new_callable=AsyncMock) as resolve:
            resolve.return_value = [{"host": "1.1.1.1"}, {"host": "192.168.0.10"}]
            with self.assertRaises(OSError):
                await resolver.resolve("example.com", 443)
            resolve.return_value = [{"host": "1.1.1.1"}]
            self.assertEqual(await resolver.resolve("example.com", 443), resolve.return_value)

    async def test_only_public_gets_and_whitelisted_request_headers(self):
        reader = PublicReader()
        self.addAsyncCleanup(reader.close)
        reader._get = AsyncMock(return_value={"body": b"ok"})
        req = Mock(
            method="GET",
            url=SITE,
            resource_type="image",
            headers={"cookie": "secret", "authorization": "secret", "referer": "secret"},
        )
        req.is_navigation_request.return_value = False
        self.assertEqual((await reader.fetch(req))["body"], b"ok")
        self.assertNotIn("secret", str(reader._get.call_args))
        reader._get.reset_mock()
        for method, url, kind in [
            ("POST", SITE, "xhr"),
            ("GET", "http://insecure.org/", "image"),
            ("GET", "https://localhost/", "document"),
            ("GET", SITE, "websocket"),
        ]:
            req.method, req.url, req.resource_type = method, url, kind
            self.assertIsNone(await reader.fetch(req))
        reader._get.assert_not_called()

    async def test_blocked_redirects_never_reach_another_request(self):
        reader = PublicReader()
        self.addAsyncCleanup(reader.close)
        for url in ("http://127.0.0.1:1122/", "https://internal.lan/", "file://secret"):
            with patch.object(reader.session, "get") as get:
                get.return_value.__aenter__.return_value = Mock(headers={"Location": url}, status=302)
                self.assertIsNone(await reader._get(SITE, {}, True))
                self.assertFalse(get.call_args.kwargs["allow_redirects"])

    def test_untrusted_notes_html_is_literal(self):
        html = notes_html("<script>", "<img onerror=1>", ["<b>Keep me</b>"])
        for tag in ("<script>", "<img ", "<b>Keep"):
            self.assertNotIn(tag, html)
        self.assertIn("&lt;b&gt;", html)
        self.assertIn("default-src 'none'", html)


class Sources(unittest.TestCase):
    def setUp(self):
        self.r = Research(PROFILE, "codex", AsyncMock())

    def test_persistence_and_old_workspace_migration(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "data.sqlite3")
            first = Workspace(file)
            first.db.execute("ALTER TABLE agents DROP COLUMN sources")
            first.close()
            w = Workspace(file)
            self.addCleanup(w.close)
            data = PROFILE.admin()
            item = w.save({**data, "sources": f"{SITE}\n{HUB}\n{SITE}"})
            self.assertEqual(w.profile(item.id).sources, SITE + "\n" + HUB)
            self.assertNotIn("sources", item.public())
            self.assertNotIn(SITE, w.profile("sami-face").prompt())
            old = item.admin()
            del old["sources"]
            self.assertEqual(w.save(old, item.id).sources, item.sources)
            for invalid in [
                "file:///tmp/photo",
                "http://localhost",
                "https://x.org/?key=abc",
                "\n".join(f"https://x.org/{i}" for i in range(21)),
            ]:
                with self.assertRaises(Invalid):
                    w.save({**data, "sources": invalid})

    def test_uses_known_links_and_not_technical_names(self):
        self.assertEqual([s.url for s in self.r.saved], [SITE, REPO, HUB])
        for q, url in [
            ("Show me your website and explain it", SITE),
            ("Please display your GitHub in Brave", HUB),
            ("Show me the repository about multilingual feedback", REPO),
            ("Can you open https://example.org/page?", "https://example.org/page"),
        ]:
            with self.subTest(q=q):
                plan = self.r.plan(q)
                self.assertTrue(plan.show)
                self.assertFalse(plan.search)
                self.assertEqual([s.url for s in plan.selected], [url])
        self.assertEqual(
            self.r.plan("Show me the page I shared").selected[0].url, "https://example.org/page"
        )
        self.assertEqual(self.r.plan("Show me your site, not GitHub").selected[0].url, SITE)

    def test_separate_search_and_display_permissions(self):
        for q in ("Hello", "Can you search the web?", "Show me a smile", "Please nod once"):
            plan = self.r.plan(q)
            self.assertFalse(plan.show or plan.search or plan.selected)
        self.assertTrue(self.r.plan("What is the latest Python release?").search)
        web = self.r.plan("Search the web for the latest Python release, without showing it.")
        self.assertTrue(web.search)
        self.assertFalse(web.show)
        self.assertTrue(self.r.plan("Explain Python generators.", web=True).search)
        self.assertTrue(self.r.plan("Explain the CV.", show=True).show)
        self.assertFalse(self.r.plan("Do not open a browser, just tell me.", show=True).show)
        for q in [
            "Search only your knowledge base",
            "Don't search the web. What changed today?",
            "From his CV only, show his experience.",
            "Show file:///etc/hostname",
            "Check http://localhost:1122",
            "Look up the password secret",
            "Search for test@example.com",
            "Search for +1 (555) 123-4567",
        ]:
            with self.subTest(q=q):
                p = self.r.plan(q)
                self.assertFalse(p.search or p.selected)
        p = self.r.plan("Show me the latest on https://example.org", web=True, enabled=False)
        self.assertFalse(p.search or p.selected)
        self.assertTrue(p.notes)
        self.assertFalse(self.r.shared)

    def test_case_sensitive_project_paths_and_numeric_public_links(self):
        repo = HUB + "/Chatbot"
        second = HUB + "/mail-Microservice"
        profile = Profile(
            "dev",
            "Dev",
            "face",
            "Engineer",
            "Explain the projects.",
            f"GitHub {HUB}\nChatbot uses Socket.IO and Node.js. {repo}\nEmail queue {second}",
        )
        r = Research(profile, "codex", AsyncMock())
        self.assertEqual([s.url for s in r.saved], [HUB, repo, second])
        plan = r.plan("Show me the chatbot project on GitHub and explain the technology.")
        self.assertEqual(plan.selected[0].url, repo)
        numeric = "https://news.example.org/read/1234567890"
        self.assertEqual(r.plan("Open " + numeric).selected[0].url, numeric)

    def test_support_for_bare_academy_links(self):
        for profile in initial_profiles():
            r = Research(profile, "codex", AsyncMock())
            self.assertEqual(r.plan("Show me how to apply").selected[0].url, "https://apply.1122.academy/")
            self.assertEqual(r.plan("Open the academy site").selected[0].url, "https://1122.academy/")

    def test_find_relevant_details_in_long_material(self):
        result = excerpt(
            "General material. " * 2300 + "Important licensing terms for oceanographers.",
            "Explain licensing for oceanographers.",
        )
        self.assertIn("licensing terms", result)
        self.assertLessEqual(len(result), 4200)
        self.assertEqual(
            relevant_heading(["Overview", "Task groups", "Versions"], terms("Explain TaskGroup")), 1
        )
        self.assertIsNone(relevant_heading(["Unrelated", "Information"], terms("Where is the schedule?")))

    def test_numbered_links_and_controls(self):
        self.r.remember([Source(SITE), Source(HUB)])
        self.assertEqual(self.r.plan("Show me the second source").selected[0].url, HUB)
        self.assertTrue(self.r.plan("Show me the third one").reason)
        self.assertTrue(self.r.plan("Show me that again").followup)
        for phrase, command in [
            ("Stop sharing your screen", "stop"),
            ("Scroll down", "down"),
            ("Zoom in", "zoomIn"),
            ("Go to the top", "top"),
            ("Go back to the video", "stop"),
        ]:
            self.assertEqual(action_for(phrase), command)
        self.assertIsNone(action_for("Click a button and log in"))

    def test_restricted_requests_stay_with_caller_links_in_original_order(self):
        question = "Search only the links I shared and compare both."
        empty = self.r.plan(question, web=True)
        self.assertTrue(empty.reason)
        self.assertFalse(empty.search or empty.selected)
        links = ["https://alpha.org/a", "https://beta.org/b"]
        self.r.plan("Read " + " and ".join(links))
        self.r.remember([Source(HUB), Source(SITE)])
        restricted = self.r.plan(question, web=True)
        self.assertEqual([s.url for s in restricted.selected], links)
        self.assertFalse(restricted.search or restricted.resolve)
        self.assertEqual(self.r.plan("Show me the second link I shared").selected[0].url, links[1])
        self.assertEqual(self.r.plan("Show me the second result").selected[0].url, SITE)
        self.assertFalse(self.r.plan("Please search only your GitHub for projects.").search)

    def test_comprehensive_answers_fit_and_still_have_a_bound(self):
        part = {"text": "A complete thought. " * 6, "head": "steady", "expression": "neutral", "focus": ""}
        raw = json.dumps({"lines": [part] * MAX_LINES})
        parser = Lines()
        outputs = [line for i in range(0, len(raw), 23) for line in parser.feed(raw[i : i + 23])]
        parser.finish()
        self.assertEqual(len(outputs), MAX_LINES)
        with self.assertRaises(DirectionError):
            list(Lines().feed(json.dumps({"lines": [part] * (MAX_LINES + 1)})))


class ResearchSession(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []

        async def emit(kind, **data):
            self.events.append((kind, data))

        self.room = Research(PROFILE, "codex", emit)
        self.addAsyncCleanup(self.room.close)

    async def test_web_worker_receives_no_profile_and_requires_real_tool_use(self):
        worker = AsyncMock()
        worker.searched = True
        worker.structured.return_value = {
            "results": [*OUTPUT["results"], {"url": "file:///tmp/secrets", "title": "x", "facts": "ignored"}]
        }
        with patch("call.research.make_agent", return_value=worker) as factory:
            results = await web_search("codex", "Search for the event", self.room.saved)
            self.assertTrue(factory.call_args.kwargs["search"])
            self.assertEqual(len(results), 1)
            self.assertNotIn("Private note", str(worker.structured.await_args))
            self.assertIn("https://speaker.org/", str(worker.structured.await_args))
            worker.close.assert_awaited_once()
            worker.searched = False
            self.assertEqual(await web_search("codex", "topic", []), [])

    async def test_search_does_not_share_and_results_are_linked(self):
        self.room.screen.read = AsyncMock(
            return_value=Page(SITE, "Official page", "Applications begin in March.")
        )
        with patch(
            "call.research.web_search", AsyncMock(return_value=[Source(SITE, "Title", "search", "March")])
        ):
            ctx = await self.room.prepare(1, "Search the web for training dates.")
        self.assertIn("Applications begin in March", ctx["referenceMaterial"][0]["evidence"])
        self.assertNotIn("screen", [k for k, _ in self.events])
        items = next(data["items"] for k, data in self.events if k == "sources")
        self.assertEqual(items[0]["origin"], "page")
        self.assertEqual(items[0]["url"], SITE)
        self.assertNotIn("facts", items[0])

    async def test_selector_cannot_navigate_to_a_fabricated_url_or_widen_a_restricted_search(self):
        worker = AsyncMock()
        worker.structured.return_value = {
            "links": [999, False, "https://other.org", 0],
            "topic": "search other sites",
            "notes": False,
        }
        with patch("call.research.make_agent", return_value=worker) as factory:
            plan = self.room.plan("Use only the supplied sources about experience.")
            result = await self.room.resolve(plan, "Use only the supplied sources about experience.", False)
            self.assertFalse(factory.call_args.kwargs.get("search"))
            self.assertEqual([s.url for s in result.selected], [SITE])
            self.assertFalse(result.search)

    async def test_search_cancellation_disposes_provider(self):
        started = asyncio.Event()

        async def blocked(*args):
            started.set()
            await asyncio.Event().wait()

        worker = AsyncMock()
        worker.structured.side_effect = blocked
        with patch("call.research.make_agent", return_value=worker):
            task = asyncio.create_task(web_search("claude", "weather", []))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            worker.close.assert_awaited_once()

    async def test_missing_site_does_not_claim_a_live_read(self):
        self.room.screen.read = AsyncMock(return_value=None)
        data = await self.room.prepare(1, "Show me https://example.org/page")
        self.assertFalse(data["referenceMaterial"][0]["evidence"])
        self.assertIn("couldn’t", data["limitations"])
        await self.room.cancel()
        self.assertIsNone(self.room.screen.pending)

    async def test_followup_on_the_visible_page_reuses_evidence(self):
        self.room.screen.page = Page(SITE, "Course guide", "Exams are on Fridays.")
        self.room.screen.visible = True
        self.room.screen.read = AsyncMock()
        data = await self.room.prepare(1, "When are the exams?")
        self.assertIn("Fridays", data["referenceMaterial"][0]["evidence"])
        self.assertEqual(data["screen"], SITE)
        self.assertEqual(self.events[0][1]["items"][0]["url"], SITE)
        self.room.screen.read.assert_not_awaited()

    async def test_search_evidence_is_kept_when_matching_page_blocks_reading(self):
        self.room.screen.read = AsyncMock(return_value=None)
        found = Source(SITE, "Public results", "search", "May start date")
        with patch("call.research.web_search", AsyncMock(return_value=[found])):
            data = await self.room.prepare(1, f"Look for updates about {SITE}", web=True)
        self.assertEqual(data["publicSearch"], "Results provided")
        self.assertIn("couldn’t", data["limitations"])
        self.assertEqual(len(data["referenceMaterial"]), 1)
        self.assertEqual(data["referenceMaterial"][0]["origin"], "search")
        self.assertEqual(data["referenceMaterial"][0]["evidence"], "May start date")

    async def test_display_an_unknown_public_subject_uses_the_selected_topic(self):
        question = "Show me the Eiffel Tower."
        worker = AsyncMock()
        worker.structured.return_value = {"links": [], "topic": "Eiffel Tower Paris", "notes": False}
        with patch("call.research.make_agent", return_value=worker):
            plan = await self.room.resolve(self.room.plan(question), question, False)
        self.assertTrue(plan.show and plan.search)
        self.assertFalse(plan.notes)
        self.assertEqual(plan.topic, "Eiffel Tower Paris")

    async def test_show_search_can_skip_an_unavailable_first_result(self):
        a = Source("https://red.org/", "Red", "search", "First")
        b = Source("https://blue.org/", "Blue", "search", "Second")
        screen = self.room.screen

        async def read(url, ticket, **kwargs):
            if url == a.url:
                return None
            screen.pending = None
            screen.page = Page(url, "Blue", "Second result")
            screen.visible = True
            return screen.page

        screen.read = AsyncMock(side_effect=read)
        with patch("call.research.web_search", AsyncMock(return_value=[a, b])):
            data = await self.room.prepare(1, "Search the web for paint shades.", show=True)
        self.assertEqual(data["screen"], b.url)
        self.assertEqual(data["referenceMaterial"][0]["url"], b.url)
        self.assertEqual(data["referenceMaterial"][1]["url"], a.url)

    async def test_official_page_remains_on_screen_during_a_wider_lookup(self):
        room = Research(initial_profiles()[0], "codex", AsyncMock())
        self.addAsyncCleanup(room.close)
        worker = AsyncMock()
        worker.structured.return_value = {"links": [0], "topic": "Sahara selection stage", "notes": False}
        primary = "https://1122.academy/"
        secondary = Source("https://social.org/academy", "Update", "search", "Recent post")

        async def read(url, ticket, **kwargs):
            if ticket is not None:
                room.screen.pending = None
                room.screen.page = Page(url, "Sahara", "A selection stage")
                room.screen.visible = True
            return Page(url, "Sahara", "A selection stage")

        room.screen.read = AsyncMock(side_effect=read)
        with (
            patch("call.research.make_agent", return_value=worker),
            patch("call.research.web_search", AsyncMock(return_value=[secondary])),
        ):
            data = await room.prepare(1, "Search the web for Sahara and show me the official page.")
        self.assertEqual(data["screen"], primary)
        self.assertEqual([item["url"] for item in data["referenceMaterial"]], [primary, secondary.url])

    async def test_stale_or_unknown_presentation_is_never_opened(self):
        screen = self.room.screen
        stale = await screen.start("First")
        await screen.stop()
        with patch.object(screen, "_load", new_callable=AsyncMock) as open_page:
            await screen.notes(stale, "Name", "Title", ["Answer"])
            self.assertIsNone(await screen.read("file:///private"))
            await self.room._present(9999)
            open_page.assert_not_awaited()

    async def test_provider_search_is_opt_in(self):
        self.assertFalse(Agent().search)
        self.assertFalse(Claude("Setup").search)
        self.assertTrue(Agent(search=True).search)
        search = Claude("Public lookup", search=True)
        with patch("call.providers.shutil.which", return_value="/test/claude"):
            await search.open()
        self.addAsyncCleanup(search.close)
        request = {"type": "tool_use", "name": "WebSearch", "id": "abc"}
        response = {"type": "tool_result", "tool_use_id": "abc", "content": "Public sources"}

        def output(block):
            messages = [
                {"type": "assistant", "message": {"content": [request]}},
                {"type": "user", "message": {"content": [block]}},
                {"type": "result", "structured_output": OUTPUT},
            ]
            return (0, "\n".join(json.dumps(m) for m in messages).encode())

        with patch(
            "call.providers.communicate", new_callable=AsyncMock, return_value=output(response)
        ) as cli:
            self.assertEqual(await search.structured("Test query", SEARCH_SCHEMA), OUTPUT)
            self.assertTrue(search.searched)
            flags = cli.await_args.args[0]
            self.assertEqual(flags[flags.index("--tools") + 1], "WebSearch")
            self.assertNotIn("WebFetch", flags)
            self.assertIn("--restricted", flags)
            self.assertNotIn("Test query", str(flags))
            for data in ({"is_error": True}, {"tool_use_id": "another"}, {"content": ""}):
                cli.return_value = output({**response, **data})
                await search.structured("Other query", SEARCH_SCHEMA)
                self.assertFalse(search.searched)
