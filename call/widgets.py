"""Origin-scoped website embeds use call-only tickets, never Studio cookies."""

import html
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web

from .access import origin
from .profiles import Invalid

STATIC = Path(__file__).parent / "static"
PAGE = (STATIC / "index.html").read_text()
PARENT = web.RequestKey("frame_parent", str)
PUBLIC = web.RequestKey("public_host", bool)


@dataclass(frozen=True)
class Ticket:
    token: str
    parent: str
    agent: str
    expires: float


class Widgets:
    def __init__(self, store):
        self.store = store
        public = os.getenv("CALL_PUBLIC_ORIGIN", "")
        self.public = origin(public, public=True) if public else ""
        self.tickets = {}

    def lookup(self, token, parent):
        entry = self.store.directory.published(token)
        if not entry or parent not in entry["origins"].splitlines():
            raise web.HTTPForbidden()
        return entry["agent"]

    def resolve(self, request):
        ticket = self.tickets.get(request.match_info["ticket"])
        if not ticket or time.monotonic() >= ticket.expires:
            raise web.HTTPUnauthorized()
        agent = self.lookup(ticket.token, ticket.parent)
        if agent != ticket.agent or request.query.get("agent", agent) != agent:
            raise web.HTTPForbidden()
        return agent

    async def loader(self, request):
        if not self.store.directory.published(request.match_info["token"]):
            raise web.HTTPNotFound()
        return web.FileResponse(STATIC / "widget.js")

    async def frame(self, request):
        token = request.match_info["token"]
        try:
            parent = origin(request.headers.get("Referer"))
        except Invalid as error:
            raise web.HTTPForbidden() from error
        key = self.lookup(token, parent)
        now = time.monotonic()
        if len(self.tickets) >= 4096:
            self.tickets = {k: v for k, v in self.tickets.items() if v.expires > now}
            if len(self.tickets) >= 4096:
                raise web.HTTPTooManyRequests()
        ticket = secrets.token_urlsafe(24)
        self.tickets[ticket] = Ticket(token, parent, key, now + 8 * 3600)
        request[PARENT] = parent
        name = html.escape(self.store.profile(key).speaker)
        markup = PAGE.replace(
            '<body data-view="lobby" data-loading>',
            f"""
        <body data-view="lobby" data-loading data-widget="{ticket}" data-parent="{parent}" data-collapsed>
          <button id="launcher" aria-label="Call {name}" disabled><svg><use href="#i-phone"/></svg><span>Call {name}</span></button>
          <button id="closeWidget" aria-label="Close call"><svg><use href="#i-close"/></svg></button>""",
        )
        return web.Response(text=markup, content_type="text/html")

    def install(self, app, status, socket, asset):
        app.router.add_get("/cdn/{token:[a-zA-Z0-9_-]+}.js", self.loader, name="widget-loader")
        app.router.add_get("/embed/{token:[a-zA-Z0-9_-]+}", self.frame, name="widget-frame")
        prefix = "/widget/{ticket:[a-zA-Z0-9_-]+}/"
        app.router.add_get(prefix + "status", status)
        app.router.add_get(prefix + "ws", socket)
        app.router.add_get(prefix + "media/{file:.+}", asset)
