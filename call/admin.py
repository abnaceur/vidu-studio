"""Administrator session boundary and JSON routes for the local Agent Studio."""

import asyncio
import contextlib
import logging
import secrets
import time
from dataclasses import dataclass

from aiohttp import web

from . import portraits
from .access import email_address
from .agent import AgentError
from .creator import Creator
from .profiles import DEFAULT_ID, SEEDS, Conflict, Invalid, provider_id
from .providers import Providers
from .widgets import PUBLIC, Widgets
from .workspace import password_hash, verify_password

STUDIO = web.AppKey("studio", object)
DATA = web.RequestKey("studio_data", dict)
SESSION_SECONDS = 8 * 3600
IDLE_SECONDS = 3600
LOG = logging.getLogger("studio")
BODY_BYTES = 256 * 1024
UPLOAD_BYTES = 4 * 1024 * 1024


def problem(message, status=400):
    return web.json_response({"error": message}, status=status)


@dataclass
class Session:
    email: str
    salt: bytes
    csrf: str
    expires: float
    last: float
    member_id: str | None = None

    def public(self):
        return dict(
            signedIn=True, email=self.email, csrf=self.csrf, role="member" if self.member_id else "admin"
        )


class Studio:
    def __init__(self, workspace, port):
        self.store = workspace
        self.widgets = Widgets(workspace)
        self.directory = workspace.directory
        self.providers = Providers(workspace)
        self.vault = workspace.vault
        self.creator = Creator(workspace)
        self.cookie = f"sami_session_{port}"
        self.sessions = {}
        self.attempts = []
        self.verifying = asyncio.Lock()

    def session(self, request, *, touch=True):
        key = request.cookies.get(self.cookie, "")
        current = self.sessions.get(key)
        if current:
            now = time.monotonic()
            account = self.directory.member(current.email) if current.member_id else self.store.account()
            if (
                now >= current.expires
                or now - current.last >= IDLE_SECONDS
                or not account
                or account["salt"] != current.salt
                or (current.member_id and account["id"] != current.member_id)
                or (request.get(PUBLIC) and not current.member_id)
            ):
                self.sessions.pop(key, None)
                return None
            if touch:
                current.last = now
        return current

    def for_call(self, request, *, touch=True):
        if "ticket" in request.match_info:
            key = self.widgets.resolve(request)
        else:
            key = request.match_info.get("key", request.query.get("agent", DEFAULT_ID))
            auth = self.session(request, touch=touch)
            if auth and auth.member_id and not self.directory.assigned(auth.member_id, key):
                raise web.HTTPForbidden()
            if not auth and (key != DEFAULT_ID or request.get(PUBLIC)):
                raise web.HTTPUnauthorized()
        profile = self.store.profile(key)
        if profile is None:
            raise web.HTTPNotFound()
        return profile

    def identity(self, request):
        user = self.session(request)
        if not user:
            return web.json_response({"signedIn": False, "configured": bool(self.store.account())})
        return web.json_response(user.public())

    async def login(self, request):
        data = request[DATA]
        email, password = data.get("email"), data.get("password")
        if not (
            isinstance(email, str)
            and isinstance(password, str)
            and 0 < len(email) <= 254
            and 0 < len(password) <= 256
        ):
            return problem("The email or password is incorrect.", 401)
        async with self.verifying:
            now = time.monotonic()
            self.attempts = [t for t in self.attempts if t > now - 60]
            if len(self.attempts) >= 7:
                return problem("Too many attempts. Wait one minute and try again.", 429)
            member = self.directory.member(email)
            account = member if member else self.store.account()
            try:
                valid = await asyncio.to_thread(
                    verify_password, account[:3] if account else None, email, password
                )
            except UnicodeError:
                valid = False
            if not valid or (request.get(PUBLIC) and not member):
                self.attempts.append(now)
                return problem("The email or password is incorrect.", 401)
            self.attempts.clear()
        self.sessions.pop(request.cookies.get(self.cookie, ""), None)
        self.sessions = {
            k: v for k, v in self.sessions.items() if v.expires > now and now - v.last < IDLE_SECONDS
        }
        if len(self.sessions) >= 16:
            self.sessions.pop(min(self.sessions, key=lambda k: self.sessions[k].last))
        token = secrets.token_urlsafe(32)
        session = Session(
            account["email"],
            account["salt"],
            secrets.token_urlsafe(32),
            now + SESSION_SECONDS,
            now,
            member["id"] if member else None,
        )
        self.sessions[token] = session
        response = web.json_response(session.public())
        response.set_cookie(
            self.cookie,
            token,
            httponly=True,
            samesite="Strict",
            secure=request.secure or request.get(PUBLIC, False),
            path="/",
            max_age=SESSION_SECONDS,
        )
        return response

    async def logout(self, request):
        self.sessions.pop(request.cookies.get(self.cookie, ""), None)
        response = web.json_response({"signedIn": False})
        response.del_cookie(self.cookie, path="/")
        return response

    async def who(self, request):
        return self.identity(request)

    def member_view(self, teams):
        """The workspace exactly as a member of these organizations receives it."""
        allowed = {agent for team in teams for agent in team["agents"]}
        agents = [
            dict(id=a.id, name=a.name, avatar=a.avatar, role=a.role)
            for a in self.store.profiles()
            if a.id in allowed
        ]
        if len(teams) == 1:
            return dict(organization=teams[0]["name"], agents=agents)
        return dict(organization=f"{len(teams)} organizations", teams=teams, agents=agents)

    async def overview(self, request):
        auth = self.session(request)
        if auth.member_id:
            return web.json_response(self.member_view(self.directory.teams(auth.member_id)))
        statuses = await self.providers.statuses(refresh=request.query.get("refresh") == "1")
        return web.json_response(
            {
                "settings": self.store.preferences(),
                "organizations": self.directory.organizations(),
                "publications": self.directory.publications(),
                "publicOrigin": self.widgets.public,
                "providers": statuses,
                "portraitJobs": self.creator.jobs(),
                "agents": [
                    dict(id=a.id, name=a.name, avatar=a.avatar, role=a.role, provider=a.provider)
                    for a in self.store.profiles()
                ],
            }
        )

    async def organization(self, request):
        data = request[DATA]
        key = request.match_info.get("org")
        if request.method == "DELETE":
            self.directory.remove(key, self.store._version(data))
        else:
            if key:
                self.store._version(data)
            key = self.directory.save(data, key)
        return web.json_response({"id": key, "organizations": self.directory.organizations()})

    async def view_as(self, request):
        """Let an administrator preview an organization from a member's point of view."""
        return web.json_response(self.member_view([self.directory.team(request.match_info["org"])]))

    async def users(self, request):
        return web.json_response({"users": self.directory.users()})

    async def member(self, request):
        org = request.match_info["org"]
        user = request.match_info.get("user")
        if request.method == "DELETE":
            self.directory.remove_user(org, user)
        elif "userId" in request[DATA]:
            if user or set(request[DATA]) != {"userId"}:
                raise Invalid("Assign an account separately from changing its login.")
            self.directory.assign_user(org, request[DATA]["userId"])
        else:
            self.directory.organization(org)
            data = request[DATA]
            email = email_address(data.get("email")) if not user else None
            password = data.get("password")
            if not isinstance(password, str) or not 12 <= len(password) <= 256:
                raise Invalid("Use a password of 12 to 256 characters.")
            salt = secrets.token_bytes(32)
            async with self.verifying:
                digest = await asyncio.to_thread(password_hash, password, salt)
            self.directory.save_user(org, user, email, salt, digest)
        return web.json_response({"organizations": self.directory.organizations()})

    async def publish(self, request):
        key = request.match_info["key"]
        if not self.store.profile(key):
            return problem("This agent no longer exists.", 404)
        self.directory.publish(key, request[DATA])
        return web.json_response({"publications": self.directory.publications()})

    async def connection(self, request):
        await self.providers.change(request.match_info["provider"], request[DATA].get("connected"))
        return await self.overview(request)

    async def settings(self, request):
        data = request[DATA]
        for key in (provider_id(data.get("setup")), provider_id(data.get("conversation"))):
            await self.providers.require(key)
        self.store.set_preferences(data)
        return await self.overview(request)

    async def draft(self, request):
        return web.json_response(await self.providers.draft(request[DATA]))

    async def portrait_asset(self, request):
        profile = self.for_call(request)
        name = request.match_info["file"]
        if profile.avatar != "portrait":
            raise web.HTTPNotFound()
        root = portraits.folder(self.store.portraits, profile.id)
        if name not in portraits.SERVED and not (
            name in portraits.POSE_FILES and portraits.prepared_poses(root)
        ):
            raise web.HTTPNotFound()
        path = root / name
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def agent(self, request):
        key = request.match_info.get("key")
        current = self.store.profile(key) if key else None
        if key and not current:
            return problem("This agent no longer exists.", 404)
        if request.method in ("GET", "HEAD"):
            return web.json_response(current.admin())
        if request.method == "DELETE":
            self.store.delete(key, request[DATA])
            return web.json_response({"deleted": True})
        data = request[DATA]
        draft = data.pop("portraitDraft", None)
        if draft is not None:
            if not isinstance(draft, str) or self.creator.draft_info(draft)["state"] != "ready":
                raise Invalid("Wait until the portrait is ready before saving.")
            if key in SEEDS:
                raise Invalid("The two original agents keep Sami's appearance.")
        provider = provider_id(data.get("provider", "default"), allow_default=True)
        if provider != "default" and (not key or current.provider != provider):
            await self.providers.require(provider)
        profile = self.store.save(data, key)
        if draft is not None:
            self.creator.queue(profile.id, draft)
        result = profile.admin()
        if draft is not None:
            result["portraitJob"] = self.creator.job(profile.id)
        return web.json_response(result, status=200 if key else 201)

    async def portrait_draft(self, request):
        if request.method == "POST":
            return web.json_response(self.creator.start_draft(request[DATA]), status=202)
        key = request.match_info["draft"]
        if "file" in request.match_info:
            path = self.creator.draft_file(key, request.match_info["file"])
            if not path:
                raise web.HTTPNotFound()
            return web.FileResponse(path)
        return web.json_response(self.creator.draft_info(key))

    async def portrait_job(self, request):
        key = request.match_info["key"]
        if not self.store.profile(key):
            return problem("This agent no longer exists.", 404)
        if request.path.endswith(".png"):
            path = self.creator.job_image(key)
            if not path:
                raise web.HTTPNotFound()
            return web.FileResponse(path)
        if request.method == "POST":
            self.creator.retry(key)
        elif request.method == "DELETE":
            self.creator.dismiss(key)
        return web.json_response({"job": self.creator.job(key), "readiness": self.creator.readiness()})

    def _assigned(self, key):
        return [o for o in self.directory.organizations() if key in o["agents"]]

    async def access(self, request):
        key = request.match_info["key"]
        if not self.store.profile(key):
            return problem("This agent no longer exists.", 404)
        if request.method == "PUT":
            self.vault.save_settings(key, request[DATA], [o["id"] for o in self._assigned(key)])
        return self._access(key)

    def _access(self, key):
        settings = self.vault.settings(key)
        settings["available"] = [dict(id=o["id"], name=o["name"]) for o in self._assigned(key)]
        return web.json_response(settings)

    async def credential(self, request):
        key = request.match_info["key"]
        if not self.store.profile(key):
            return problem("This agent no longer exists.", 404)
        credential = request.match_info.get("credential")
        if request.method == "DELETE":
            self.vault.remove_credential(key, credential)
        else:
            self.vault.save_credential(key, request[DATA], credential)
        return self._access(key)

    async def resume(self, app):
        self.creator.start()

    async def close(self, app):
        await self.creator.close()
        await self.providers.close()
        self.sessions.clear()
        self.store.close()

    def install(self, app, page):
        app[STUDIO] = self
        app.on_startup.append(self.resume)
        app.on_cleanup.append(self.close)
        app.router.add_get("/admin", page)
        app.router.add_get("/admin/", page)
        api = "/admin/api/"
        app.router.add_get(api + "session", self.who)
        app.router.add_post(api + "login", self.login)
        app.router.add_post(api + "logout", self.logout)
        app.router.add_get(api + "workspace", self.overview)
        app.router.add_get(api + "users", self.users)
        orgs = api + "organizations"
        org = orgs + "/{org}"
        users = org + "/users"
        app.router.add_post(orgs, self.organization)
        app.router.add_put(org, self.organization)
        app.router.add_delete(org, self.organization)
        app.router.add_get(org + "/view", self.view_as)
        app.router.add_post(users, self.member)
        app.router.add_put(users + "/{user}", self.member)
        app.router.add_delete(users + "/{user}", self.member)
        app.router.add_put(api + "agents/{key}/cdn", self.publish)
        app.router.add_put(api + "providers/{provider}", self.connection)
        app.router.add_put(api + "settings", self.settings)
        app.router.add_post(api + "draft", self.draft)
        app.router.add_get(api + "portraits/{key:[a-z0-9-]+}/{file:.+}", self.portrait_asset)
        app.router.add_post(api + "agents", self.agent)
        app.router.add_get(api + "agents/{key}", self.agent)
        app.router.add_put(api + "agents/{key}", self.agent)
        app.router.add_delete(api + "agents/{key}", self.agent)
        app.router.add_post(api + "portrait-drafts", self.portrait_draft)
        app.router.add_get(api + "portrait-drafts/{draft:[0-9a-f]+}", self.portrait_draft)
        app.router.add_get(api + "portrait-drafts/{draft:[0-9a-f]+}/{file:[a-z]+\\.png}", self.portrait_draft)
        job = api + "agents/{key}/portrait-job"
        app.router.add_get(job, self.portrait_job)
        app.router.add_post(job, self.portrait_job)
        app.router.add_delete(job, self.portrait_job)
        app.router.add_get(job + ".png", self.portrait_job)
        app.router.add_get(api + "agents/{key}/access", self.access)
        app.router.add_put(api + "agents/{key}/access", self.access)
        app.router.add_post(api + "agents/{key}/credentials", self.credential)
        app.router.add_put(api + "agents/{key}/credentials/{credential}", self.credential)
        app.router.add_delete(api + "agents/{key}/credentials/{credential}", self.credential)


@web.middleware
async def api_guard(request, handler):
    if not request.path.startswith("/admin/api/"):
        return await handler(request)
    studio = request.app[STUDIO]
    writing = request.method not in ("GET", "HEAD")
    expected = studio.widgets.public if request.get(PUBLIC) else f"{request.scheme}://{request.host}"
    if writing and request.headers.get("Origin") != expected:
        return problem("Open Agent Studio on this computer to continue.", 403)
    if handler not in (studio.who, studio.login):
        auth = studio.session(request)
        if not auth:
            return problem("Your session expired. Sign in again.", 401)
        if auth.member_id and handler not in (studio.portrait_asset, studio.overview, studio.logout):
            return problem("Administrator access is required.", 403)
        if writing and not secrets.compare_digest(
            request.headers.get("X-CSRF-Token", "").encode(), auth.csrf.encode()
        ):
            return problem("Your session changed. Reload the page to continue.", 403)
    if writing:
        if request.content_type != "application/json":
            return problem("Send JSON data.", 415)
        upload = handler == studio.portrait_draft
        if request.content_length is None or request.content_length > (UPLOAD_BYTES if upload else BODY_BYTES):
            return problem("The request is too large.", 413)
        data = None
        with contextlib.suppress(ValueError, UnicodeError, RecursionError):
            data = await request.json()
        if not isinstance(data, dict):
            return problem("A JSON object is required.")
        request[DATA] = data
    try:
        return await handler(request)
    except Conflict as error:
        return problem(str(error), 409)
    except Invalid as error:
        return problem(str(error))
    except AgentError as error:
        return problem(str(error), 502)
    except TimeoutError:
        return problem("The provider timed out. Try again.", 504)
    except web.HTTPNotFound:
        return problem("This item or action is unavailable. Reload the page or restart Agent Studio.", 404)
    except web.HTTPException:
        raise
    except Exception as error:
        LOG.warning("Admin request failed (%s)", type(error).__name__)
        return problem("The operation failed. Please retry.", 500)
