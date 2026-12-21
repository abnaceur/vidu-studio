"""One private Brave instance per call. Only the selected tab can be presented."""

import asyncio
import contextlib
import html
import logging
import os
import re
import shutil
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

import aiohttp
from playwright.async_api import Error as BrowserError
from playwright.async_api import async_playwright

from .public_web import PublicReader, public_url
from .web_controls import COMMIT, CONTENT, FIND, PRIVATE_TEXT, SAFE_KEYS, SCROLL, ActionError, Controls

LOG = logging.getLogger("brave")
VIEW = {"width": 960, "height": 640}
# Some docs stack a fixed site header, breadcrumbs and a section bar. Respect
# the site's own scroll margins, then uncover only the part hidden by those bars.
FOCUS_HEADING = """async node => {
    node.scrollIntoView({block: "start", behavior: "instant"})
    await new Promise(requestAnimationFrame)
    const rect = node.getBoundingClientRect()
    const x = rect.left + rect.width / 2
    let top = 0
    for (let i = 0; i < 5; i++) {
        const bar = document.elementsFromPoint(x, top + 2).find(el => {
            if (el.contains(node) || el.tagName === "THEAD") return false
            if (!["fixed", "sticky"].includes(getComputedStyle(el).position)) return false
            const r = el.getBoundingClientRect()
            return r.width > innerWidth / 3 && r.bottom <= innerHeight * 0.4
        })
        if (!bar) break
        top = bar.getBoundingClientRect().bottom
    }
    if (rect.top < top + 12) window.scrollBy({top: rect.top - top - 12, behavior: "instant"})
}"""
BLOCK_PAGE = re.compile(
    r"captcha|just a moment|access denied|robot check|security verification|attention required|"
    r"page not found|verify (?:that )?you(?:’re| are) human|please wait while we verify|"
    r"we suspect this request is automated|too many requests|automated requests|page unavailable",
    re.I,
)
# Deny direct networking, even for requests outside Playwright's routing API.
# Only PublicReader connects to the internet. No connection to the user's browser.
ARGS = [
    "--no-first-run",
    "--disable-sync",
    "--disable-background-networking",
    "--disable-quic",
    "--proxy-server=http://offline.invalid:443",
    "--proxy-bypass-list=<-loopback>",
    "--host-resolver-rules=MAP * ~NOTFOUND",
    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
    "--disable-extensions",
    "--mute-audio",
    "--autoplay-policy=user-gesture-required",
]


def executable():
    override = os.environ.get("BRAVE_PATH")
    if override:
        return shutil.which(override)
    return shutil.which("brave-browser") or shutil.which("brave-browser-stable") or shutil.which("brave")


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    section: str = ""
    kind: str = "site"


def relevant_heading(headings, words):
    """Choose a heading locally. Do not expose caller text to the page's scripts."""
    best, index = 0, None
    for i, heading in enumerate(headings):
        if len(heading) > 140:
            continue
        parts = [w.removesuffix("s") for w in re.findall(r"[\w]+", heading.lower())]
        matches = {word for word in parts if len(word) > 3 and word in words}
        compact = "".join(parts)
        score = 3 * len(matches)
        if len(compact) >= 5 and compact in words:
            score += 6
        if score > best:
            best, index = score, i
    return index


class Tab:
    def __init__(self, context, offline, review=None):
        self.context = context
        self.review = review
        self.reader = None if offline else PublicReader(self.submit if review else None)
        self.page = self.capture = self.redirect = self.document = None
        self.fetching = set()
        self.action_requests = set()
        self.navigating = False
        self.committed = asyncio.Event()
        self.intent = self.origin = self.denied = ""
        self.approved = self.submitted = False

    async def approve(self, label):
        if not self.review or not await self.review(label, self.origin):
            raise ActionError("That action was cancelled.")
        self.approved = True

    async def submit(self, request, url, body):
        """Keep ambient analytics and unsolicited writes out of the agent's tab."""
        if self.intent not in ("click", "search", "press", "select") or self.submitted:
            return False
        if urlsplit(url).netloc != urlsplit(self.origin).netloc or request.frame != self.page.main_frame:
            return False
        payload = body.decode("utf-8", "replace")
        if PRIVATE_TEXT.search(payload) or re.search(r"\b(passwd|password|cvv|creditcard)\b", payload, re.I):
            self.denied = "Private fields cannot be submitted in the call."
            return False
        fields = dict(parse_qsl(payload, keep_blank_values=True))
        # Ordinary public search forms are equivalent to a search in the address bar.
        search = (
            request.method == "POST"
            and self.intent == "search"
            and bool(fields.keys() & {"q", "query", "search", "term", "s"})
            and fields.keys()
            <= {"q", "query", "search", "s", "lang", "term", "page", "limit", "sort", "filter"}
        )
        if not search and not request.is_navigation_request():
            if self.intent not in ("click", "press") or (not body and not self.approved):
                return False
            if re.search(r"/(?:track|metrics|telemetry|analytics|events|log|collect|beacon)\b", url, re.I):
                return False
        self.submitted = True
        self.action_requests.add(asyncio.current_task())
        if not search and not self.approved:
            try:
                await self.approve(f"{request.method} {urlsplit(url).path[:95]}")
            except ActionError:
                self.denied = "The submission was cancelled."
                return False
        return True

    async def open(self):
        async def block_socket(ws):
            await ws.close()

        await self.context.route("**/*", self.route)
        await self.context.route_web_socket("**/*", block_socket)
        self.page = await self.context.new_page()
        self.page.set_default_timeout(3500)
        self.page.on("framenavigated", self._committed)
        self.context.on("page", lambda page: asyncio.create_task(page.close()))
        self.page.on("download", lambda item: asyncio.create_task(item.cancel()))
        self.page.on("filechooser", lambda chooser: asyncio.create_task(chooser.set_files([])))

    def _committed(self, frame):
        if frame == self.page.main_frame:
            self.committed.set()

    async def route(self, route):
        request = route.request
        try:
            # A document navigation must have been started by the app, or by
            # a deliberate action in this tab. No popups or iframe navigations.
            if self.reader and (
                not request.is_navigation_request()
                or (
                    request.frame == self.page.main_frame
                    and public_url(request.url)
                    and (
                        self.document == public_url(request.url, resource=True)
                        or self.intent in ("click", "search", "press", "select", "back", "forward", "reload")
                    )
                )
            ):
                if request.is_navigation_request():
                    self.document = None
                fetch = asyncio.create_task(self.reader.fetch(request))
                self.fetching.add(fetch)
                if self.intent and request.is_navigation_request():
                    self.navigating = True
                    self.committed.clear()
                    self.action_requests.add(fetch)
                try:
                    data = await fetch
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    data = None
                finally:
                    self.fetching.discard(fetch)
                    self.action_requests.discard(fetch)
                if isinstance(data, str):
                    self.redirect = data
                    # Leave the document alone until the vetted destination opens.
                    # A blank 200 response would leave an extra entry in browser history.
                    return await route.fulfill(status=204, body="")
                elif data:
                    if request.is_navigation_request() and data.get("status", 200) >= 400:
                        # Do not display diagnostic pages containing a caller's network details.
                        return await route.fulfill(
                            status=data["status"],
                            content_type="text/html",
                            body="<title>Page unavailable</title><main style='margin:10%;font:22px system-ui'>"
                            "<h2>Page unavailable</h2>This site could not serve the request. "
                            "Go back or try another source.</main>",
                        )
                    return await route.fulfill(**data)
        except (aiohttp.ClientError, OSError, ValueError, TimeoutError, BrowserError, RuntimeError):
            pass
        with contextlib.suppress(BrowserError):
            if request.is_navigation_request() and request.method != "GET":
                # A cancelled submission must keep the current form and its values.
                self.denied = self.denied or "The form could not be submitted."
                await route.fulfill(status=204, body="")
            else:
                await route.abort("blockedbyclient")

    async def visit(self, url, focus=()):
        self.reader.replenish()
        for _ in range(5):
            if not public_url(url):
                return None
            self.redirect = None
            self.document = public_url(url, resource=True)
            try:
                response = await self.page.goto(url, wait_until="commit", timeout=9500)
            except BrowserError:
                if not self.redirect:
                    raise
            if self.redirect:
                url = self.redirect
                continue
            if not response:
                return await self.inspect(focus)
            if not response.ok:
                return None
            break
        else:
            return None
        # Wait for the useful part of a document without waiting for every ad
        # or third-party script. This also handles client-rendered portfolios.
        with contextlib.suppress(BrowserError):
            await self.page.wait_for_load_state("domcontentloaded", timeout=3800)
        is_image = response.headers.get("content-type", "").startswith("image/")
        if not is_image:
            with contextlib.suppress(BrowserError):
                await self.page.wait_for_function(
                    "document.body?.innerText.trim().length > 80", timeout=1800
                )
        with contextlib.suppress(BrowserError):
            await self.page.wait_for_load_state("load", timeout=750)
        return await self.inspect(focus, is_image=is_image)

    async def inspect(self, focus=(), *, is_image=False):
        title = " ".join((await self.page.title()).split())[:160]
        text = await self.page.evaluate(CONTENT)
        current = public_url(self.page.url)
        if not current or BLOCK_PAGE.search(title) or (not is_image and BLOCK_PAGE.search(text[:250])):
            return None
        if (
            not is_image
            and not text.strip()
            and not await self.page.locator(
                "canvas:visible, img:visible, input:visible, button:visible, svg:visible"
            ).count()
        ):
            return None
        section = ""
        if focus and not urlsplit(current).fragment:
            with contextlib.suppress(BrowserError):
                nodes = self.page.locator("h2:visible, h3:visible, h4:visible, dt.sig:visible")
                headings = (await nodes.all_inner_texts())[:240]
                index = relevant_heading(headings, focus)
                if index is not None:
                    await nodes.nth(index).evaluate(FOCUS_HEADING, timeout=1100)
                    section = " ".join(headings[index].split())[:110]
        return Page(current, title or urlsplit(current).hostname, text, section)

    async def history(self, direction):
        if direction == "reload":
            return await self.visit(self.page.url)
        # Filter out the empty document and any non-web entries.
        data = await self.capture.send("Page.getNavigationHistory")
        index = data["currentIndex"] + (-1 if direction == "back" else 1)
        if not 0 <= index < len(data["entries"]) or not public_url(data["entries"][index]["url"]):
            raise ActionError(f"There’s no page to go {direction} to.")
        step = self.page.go_back if direction == "back" else self.page.go_forward
        await step(wait_until="commit", timeout=9800)

    async def perform(self, controls, op, key, value, point=None):
        """Act in this document and re-read the result after navigations or DOM updates."""
        self.reader.replenish()
        self.intent, self.origin = op, public_url(self.page.url)
        self.redirect = None
        self.denied = ""
        self.approved = self.submitted = False
        self.navigating = False
        label = ""
        before = self.page.url
        try:
            if op in ("back", "forward", "reload"):
                info = await self.history(op)
                if info:
                    return op, info
            elif op == "find":
                if not value.strip() or not await self.page.evaluate(FIND, value):
                    raise ActionError("That text isn’t on the current page.")
                label = value
            elif op == "press":
                keyboard = SAFE_KEYS.get(value.lower())
                if not keyboard:
                    raise ActionError("That key is unavailable in the shared tab.")
                current = next((item for item in controls.items if item.focused), None)
                if current:
                    controls.get(current.id)
                    if keyboard in ("Enter", "Space") and COMMIT.search(current.name):
                        await self.approve(current.name)
                    if keyboard == "Enter" and current.search:
                        self.intent = "search"
                await self.page.keyboard.press(keyboard)
                label = keyboard
            else:
                try:
                    label = await controls.apply(op, key, value, self.approve, point=point)
                except BrowserError:
                    # A new document can dispose the control before the click
                    # returns. Wait for its result without ever repeating the click.
                    if not self.navigating:
                        raise
                    label = controls.get(key).name
            # Let navigation and client-side updates settle without waiting for ads.
            await self.page.wait_for_timeout(210 if op in ("fill", "find", "hover") else 420)
            # A form confirmation can take much longer than a click. Keep this
            # action open for its own request, including fetch-based forms.
            if self.action_requests:
                await asyncio.gather(*self.action_requests, return_exceptions=True)
                await self.page.wait_for_timeout(260)
            if self.denied:
                raise ActionError(self.denied)
            if self.redirect:
                return label, await self.visit(self.redirect)
            if self.navigating:
                async with asyncio.timeout(6):
                    await self.committed.wait()
            if self.navigating or before != self.page.url or op in ("search", "back", "forward"):
                with contextlib.suppress(BrowserError):
                    await self.page.wait_for_load_state("domcontentloaded", timeout=4900)
                with contextlib.suppress(BrowserError):
                    await self.page.wait_for_load_state("load", timeout=550)
            if self.redirect:
                return label, await self.visit(self.redirect)
            # A client-side router can replace the execution context once
            # more after the initial commit. Retry the observation only.
            for attempt in range(3):
                try:
                    info = await self.inspect()
                    if info or attempt == 2 or self.page.is_closed():
                        return label, info
                except BrowserError:
                    if attempt == 2 or self.page.is_closed():
                        raise
                await asyncio.sleep(0.35)
        finally:
            self.intent = self.origin = ""
            self.approved = False
            for task in self.action_requests:
                task.cancel()
            self.action_requests.clear()

    async def close(self):
        reader, self.reader = self.reader, None
        try:
            if reader:
                for fetch in self.fetching:
                    fetch.cancel()
                await asyncio.gather(*self.fetching, return_exceptions=True)
                await reader.close()
            with contextlib.suppress(BrowserError, TimeoutError):
                async with asyncio.timeout(1.5):
                    await self.context.unroute_all(behavior="wait")
        finally:
            with contextlib.suppress(BrowserError):
                await self.context.close()


def notes_html(speaker, subject, points):
    """A local page for visual answers with no single website to demonstrate."""
    headings = html.escape(subject[:130])
    items = "".join(f"<li>{html.escape(text)}</li>" for text in points if text.strip())
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>Call notes</title><style>
    * {{box-sizing:border-box}} body{{margin:0;padding:5% 23% 16% 6%;background:#f7f8fb;color:#172030;
    font:500 clamp(19px,2.15vw,26px)/1.44 system-ui;overflow-wrap:anywhere}}
    header{{letter-spacing:.06em;font-size:.72em;text-transform:uppercase;color:#304ff0;font-weight:700}}
    h1{{font-size:1.55em;line-height:1.15;letter-spacing:-.035em;margin:.58em 0 .84em}}
    ol{{list-style:none;counter-reset:point;padding:0;margin:0}}
    li{{counter-increment:point;display:flex;gap:.9em;align-items:flex-start;padding:.88em 0;
    border-top:1px solid #d8dfea}} li:before{{content:counter(point,decimal-leading-zero);
    color:#304ff0;font:600 .8em/1.8 monospace;flex:none}}</style>
    <header>{html.escape(speaker)} &nbsp; / &nbsp; AI call notes</header><h1>{headings}</h1><ol>{items}</ol>"""


def home_html(shortcuts):
    cards = []
    for url in shortcuts:
        parsed = urlsplit(url)
        if not public_url(url):
            continue
        name = parsed.hostname.removeprefix("www.")
        title = name + parsed.path.rstrip("/")
        cards.append(
            f'<a href="{html.escape(url)}"><b>{html.escape(name[0].upper())}</b>'
            f"<span>{html.escape(title)}</span><i>↗</i></a>"
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>New tab</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f7f8fb;color:#172030;font:500 21px/1.5 system-ui}
    main{max-width:820px;margin:8% auto;padding:0 5%}
    small{color:#3753ee;font-size:15px;font-weight:750;letter-spacing:.1em}
    h1{margin:12px 0 9px;font-size:43px;line-height:1.12;letter-spacing:-1.6px}
    p{margin:0 0 32px;color:#535c70}
    a{display:flex;align-items:center;text-decoration:none;background:white;border:1px solid #dedfec;
    border-radius:16px;padding:16px 18px;margin:12px 0;gap:18px;font-size:20px;color:#171f31}
    b{display:grid;place-items:center;width:40px;height:40px;background:#edf0ff;color:#3753ee;
    border-radius:12px}span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
    i{font:500 23px system-ui;color:#3753ee}</style>
    <main><small>BRAVE &nbsp; / &nbsp; NEW TAB</small><h1>Where should we go?</h1>
    <p>Ask me to open a website, find a topic or follow a link.</p>"""
        + "".join(cards[:3])
        + "</main></html>"
    )


class Screen:
    """Read pages in disposable contexts and stream just the requested one."""

    def __init__(self, emit):
        self.emit = emit
        self.driver = self.browser = self.active = self.pump = None
        self.lock = asyncio.Lock()
        self.change = asyncio.Event()
        self.serial = 0
        self.pending = None
        self.zoom = 0
        self.page = None
        self.visible = False
        self.operation = asyncio.Lock()
        self.approval = None
        self.approval_id = 0

    async def _tab(self, offline, interactive=False):
        async with self.lock:
            if not self.browser or not self.browser.is_connected():
                path = executable()
                if not path:
                    raise OSError("Missing Brave")
                if not self.driver:
                    self.driver = await async_playwright().start()
                env = {
                    key: os.environ[key] for key in ("HOME", "LANG", "PATH", "TMPDIR") if key in os.environ
                }
                self.browser = await self.driver.chromium.launch(
                    executable_path=path,
                    headless=True,
                    chromium_sandbox=True,
                    args=ARGS,
                    env=env,
                    timeout=8500,
                )
            context = await self.browser.new_context(
                viewport=VIEW,
                service_workers="block",
                accept_downloads=False,
                permissions=[],
                locale="en-US",
                reduced_motion="reduce",
                java_script_enabled=not offline,
            )
        return Tab(context, offline, self.review if interactive else None)

    def resolve_review(self, key, accept):
        if self.approval and not self.approval.done() and key == self.approval_id:
            self.approval.set_result(accept is True)

    async def review(self, label, origin):
        if not self.visible or not origin or self.approval:
            return False
        serial = self.serial
        self.approval_id += 1
        key = self.approval_id
        future = self.approval = asyncio.get_running_loop().create_future()
        try:
            await self.emit(
                "review", serial=serial, key=key, host=urlsplit(origin).hostname, label=label[:125]
            )
            async with asyncio.timeout(35):
                return await future and self.serial == serial and self.visible
        except TimeoutError:
            return False
        finally:
            self.approval = None
            await self.emit("review", serial=serial, key=key, closed=True)

    async def _pause(self):
        self.resolve_review(self.approval_id, False)
        self.visible = False
        self.pending = None
        pump, self.pump = self.pump, None
        if pump and pump is not asyncio.current_task():
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

    async def _clear(self):
        tab = self.active
        self.active = self.page = None
        await self._pause()
        if tab:
            await tab.close()

    async def start(self, label):
        self.serial += 1
        ticket = self.serial
        await self._pause()
        if self.serial == ticket:
            self.pending = ticket
            await self.emit("screen", state="opening", serial=ticket, title=label)
        return ticket

    async def stop(self, message="", *, discard=False):
        """Stopping the feed preserves the page. Closing the tab also discards the session."""
        self.serial += 1
        try:
            await self.emit(
                "screen",
                state="closed",
                serial=self.serial,
                message=message,
                retained=bool(self.active and not discard),
            )
        finally:
            if discard:
                await self._clear()
            else:
                await self._pause()

    async def _activate(self, tab, info, ticket):
        frame = await self._frame(tab)
        if self.pending != ticket or self.serial != ticket:
            return False
        old = self.active
        if old is not tab:
            self.zoom = 0
        self.active, self.page, self.pending, self.visible = tab, info, None, True
        try:
            await self.emit(
                "screen",
                state="active",
                serial=ticket,
                title=info.title,
                url=info.url,
                pageKind=info.kind,
                image=frame,
            )
            if self.active is tab and ticket == self.serial:
                self.pump = asyncio.create_task(self._stream(tab, ticket, frame))
        finally:
            if old and old is not tab:
                await old.close()
        return True

    async def resume(self, shortcuts=()):
        if self.visible:
            return self.page
        ticket = await self.start("Opening Brave")
        try:
            async with self.operation:
                if self.pending != ticket:
                    return
                if self.active and not self.active.page.is_closed():
                    info = await self.current()
                    if info and await self._activate(self.active, info, ticket):
                        return info
                return await self._load("", None, ticket, home=home_html(shortcuts))
        except (OSError, BrowserError, TimeoutError):
            return None
        finally:
            if self.pending == ticket:
                await self.stop("Couldn’t open Brave. Try again.", discard=True)

    async def read(self, url, ticket=None, *, focus=()):
        if not public_url(url):
            return None
        if ticket is None:
            return await self._load(url, None, ticket)
        async with self.operation:
            if ticket != self.pending:
                return None
            return await self._load(url, None, ticket, focus)

    async def notes(self, ticket, speaker, question, points):
        if ticket is None or self.pending != ticket or not points:
            return
        async with self.operation:
            result = await self._load("", notes_html(speaker, question, points), ticket)
        if not result and self.pending == ticket:
            await self.stop("Brave couldn’t open. You can still read the answer in the conversation.")

    async def _load(self, url, notes, ticket, focus=(), *, home=None):
        interactive = ticket is not None
        reusable = (
            interactive and url and self.active and self.active.reader and not self.active.page.is_closed()
        )
        tab = None
        try:
            async with asyncio.timeout(16):
                if reusable:
                    tab = self.active
                else:
                    tab = await self._tab(offline=bool(notes), interactive=interactive)
                    await tab.open()
                if notes or home:
                    await tab.page.set_content(notes or home)
                    info = Page(
                        "", "Call notes" if notes else "New tab", "", kind="notes" if notes else "home"
                    )
                else:
                    info = await tab.visit(url, focus)
                if info and interactive and self.pending == ticket:
                    await self._activate(tab, info, ticket)
                return info
        except (OSError, BrowserError, TimeoutError) as error:
            LOG.debug("Brave page unavailable (%s)", type(error).__name__)
            return None
        finally:
            if tab and not reusable and tab is not self.active:
                await tab.close()

    async def current(self):
        """Read the present DOM, including changes made by the site's own app."""
        if not self.active:
            return None
        if self.active.page.url == "about:blank":
            return self.page if self.page and self.page.kind != "site" else None
        try:
            tab = self.active
            info = await tab.inspect()
            if tab is self.active and info:
                if self.page and self.page.url == info.url and self.page.text == info.text:
                    return self.page
                self.page = info
                return info
        except BrowserError:
            pass
        return None

    async def perform(self, controls, op, key=0, value="", *, point=None):
        """Called inside the operation lock after observing the page."""
        tab = self.active
        if not tab or controls.page is not tab.page or not tab.reader:
            raise ActionError("Open a public web page to use that control.")
        if not isinstance(value, str) or len(value) > 700:
            raise ActionError("Keep the field text under 701 characters.")
        try:
            async with asyncio.timeout(48):
                label, info = await tab.perform(controls, op, key, value, point)
                if not info:
                    if self.active is tab:
                        self.page = Page(public_url(tab.page.url), "Page unavailable", "", kind="blocked")
                        await self.refresh()
                    raise ActionError("I couldn’t verify what opened. Try a different link.")
                if self.active is not tab:
                    raise ActionError("The tab has already changed.")
                self.page = info
                await self.refresh()
                return label
        except (BrowserError, TimeoutError) as error:
            LOG.debug("Brave action failed (%s)", type(error).__name__, exc_info=True)
            raise ActionError(tab.denied or "That control didn’t respond. Try another item.") from error
        finally:
            self.change.set()

    async def indicate(self, controls, key):
        """Show the live target in the call, without drawing into the site itself."""
        if not self.visible or not self.active or self.active.page is not controls.page:
            return
        serial = self.serial
        el = await controls.element(controls.get(key))
        try:
            await el.scroll_into_view_if_needed(timeout=1800)
            box = await el.bounding_box()
            if not box or not self.visible or self.serial != serial:
                return
            size = controls.page.viewport_size
            self.change.set()
            await self.emit(
                "target",
                serial=serial,
                x=box["x"] / size["width"],
                y=box["y"] / size["height"],
                width=box["width"] / size["width"],
                height=box["height"] / size["height"],
            )
            await controls.page.wait_for_timeout(340)
        finally:
            await el.dispose()

    async def refresh(self):
        if self.visible and self.page:
            await self.emit(
                "tab",
                serial=self.serial,
                title=self.page.title,
                url=self.page.url,
                pageKind=self.page.kind,
            )
            self.change.set()

    async def point(self, x, y):
        if not self.visible or not self.active or not self.active.reader:
            return
        if not all(type(n) in (int, float) and 0 <= n <= 1 for n in (x, y)):
            return
        async with self.operation:
            if not self.active or not self.visible:
                return
            tab = self.active
            size = tab.page.viewport_size
            point = [min(size[k] - 1, n * size[k]) for n, k in ((x, "width"), (y, "height"))]
            async with Controls(tab.page, point) as controls:
                target = controls.get(1)
                if target.options or target.editable:
                    await self.emit(
                        "field",
                        serial=self.serial,
                        x=x,
                        y=y,
                        name=target.name[:85],
                        options=target.options,
                        search=target.search,
                        url=tab.page.url,
                    )
                    return
                await self.perform(controls, "click", 1, point=point)

    async def field(self, event):
        """A pointer-based edit from the caller must still match the selected field."""
        x, y = event.get("x"), event.get("y")
        if not all(type(n) in (int, float) and 0 <= n <= 1 for n in (x, y)):
            return
        async with self.operation:
            tab = self.active
            if not tab or not self.visible or event.get("url") != tab.page.url:
                return
            size = tab.page.viewport_size
            point = [x * size["width"], y * size["height"]]
            async with Controls(tab.page, point) as controls:
                target = controls.get(1)
                if target.name[:85] != event.get("name"):
                    raise ActionError("The form changed. Select the field again.")
                op = "select" if target.options else "search" if event.get("enter") else "fill"
                await self.perform(controls, op, 1, event.get("value", ""))

    @staticmethod
    async def _frame(tab):
        # Copy the actual viewport without waiting for web fonts or an idle page.
        async with asyncio.timeout(4):
            if tab.capture is None:
                tab.capture = await tab.context.new_cdp_session(tab.page)
            result = await tab.capture.send("Page.captureScreenshot", {"format": "jpeg", "quality": 83})
            return result["data"]

    async def _stream(self, tab, ticket, previous):
        missed = 0
        try:
            while ticket == self.serial:
                # Send changes only. Scrolling wakes the capture immediately.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.change.wait(), 0.37)
                self.change.clear()
                try:
                    frame = await self._frame(tab)
                except (BrowserError, TimeoutError) as exc:
                    missed += 1
                    if tab.page.is_closed() or missed >= 3:
                        raise
                    LOG.debug("Skipped one Brave frame (%s)", type(exc).__name__)
                    continue
                missed = 0
                if ticket == self.serial and self.page and not self.operation.locked():
                    if public_url(tab.page.url) != self.page.url and await self.current():
                        await self.refresh()
                if frame != previous and ticket == self.serial:
                    await self.emit("frame", serial=ticket, image=frame)
                    previous = frame
        except (OSError, BrowserError, TimeoutError):
            if ticket == self.serial:
                await self.stop("The shared tab closed.", discard=True)

    async def control(self, action):
        if action == "stop":
            return await self.stop()
        if not self.active:
            return
        page = self.active.page
        try:
            if action in ("up", "down", "top", "bottom"):
                await page.evaluate(SCROLL, action)
            elif action in ("zoomIn", "zoomOut"):
                self.zoom = max(-1, min(3, self.zoom + (1 if action == "zoomIn" else -1)))
                await page.set_viewport_size({k: round(v / 1.23**self.zoom) for k, v in VIEW.items()})
            self.change.set()
        except BrowserError:
            pass

    async def close(self):
        self.serial += 1
        try:
            await self._clear()
        finally:
            if self.browser:
                with contextlib.suppress(BrowserError):
                    await self.browser.close()
            if self.driver:
                await self.driver.stop()
