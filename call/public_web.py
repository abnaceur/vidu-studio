"""Public HTTPS access for the isolated Brave tab and disposable research pages."""

import ipaddress
import re
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit, urlunsplit

import aiohttp

# Bare web addresses also occur in spoken transcripts and in the academy notes.
LINK = re.compile(
    r"(?<![@\w./:-])(?:https?://[^\s<>\"'“”‘’]+|"
    r"(?:[a-z0-9-]+\.)+(?:com|org|edu|gov|net|co|ae|fr|uk|dev|io|ai|app|me|tech|academy|school|info|de|ca|us|in|eu|xyz|cloud|design|pro|store|codes|site|online|so|gg|ly|tv|page|museum)"
    r"(?![\w@:-]|\.\w)(?:[/?#][^\s<>\"'“”‘’]*)?)",
    re.I,
)
PRIVATE = re.compile(
    r"(?:^|[._-])(?:api[-_]?key|session(?:id)?|token|secret|pass(?:word|wd)?|credential|"
    r"auth(?:orization)?|signature|sig|ticket|jwt|bearer|key|code|csrf|otp)(?:$|[._-])",
    re.I,
)
HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})")
BLOCKED = ("localhost", "internal", "local", "home", "arpa", "lan", "test", "invalid", "onion", "example")


def public_url(value, *, resource=False):
    """Accept an unambiguous public DNS name, never credentials or local URLs.

    This is the syntax check. DNS results are checked separately at connection time.
    """
    if not isinstance(value, str) or not 1 <= len(value) <= (8192 if resource else 1200):
        return ""
    if re.search(r"[\s\\\x00-\x1f\x7f\ud800-\udfff]", value):
        return ""
    try:
        url = urlsplit(value)
        if url.scheme not in (("https",) if resource else ("https", "http")):
            return ""
        if not url.hostname or url.username is not None or url.port not in (None, 443):
            return ""
        host = url.hostname.encode("idna").decode().lower()
        if len(host) > 253 or not HOST.fullmatch(host) or host.split(".")[-1] in BLOCKED:
            return ""
        if not resource:
            if any(PRIVATE.search(k) for k, _ in parse_qsl(url.query, keep_blank_values=True)):
                return ""
            if re.search(r"(?:token|password|secret|signature|access_key|api_key)=", unquote(value), re.I):
                return ""
        return urlunsplit(("https", host, url.path or "/", url.query, url.fragment if not resource else ""))
    except (UnicodeError, ValueError):
        return ""


def links(text, *, explicit_only=False):
    for match in LINK.finditer(text):
        raw = match.group().rstrip(".,;:!?]}>")
        if explicit_only and "://" not in raw:
            continue
        while raw.endswith(")") and raw.count(")") > raw.count("("):
            raw = raw[:-1]
        url = public_url(raw if "://" in raw else "https://" + raw)
        if url:
            yield url


def public_address(value):
    ip = ipaddress.ip_address(value)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip in ipaddress.ip_network("64:ff9b::/96"):
            return False
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local)


class PublicResolver(aiohttp.ThreadedResolver):
    async def resolve(self, host, *args, **kwargs):
        # The connector uses these numeric addresses directly. No second DNS lookup.
        records = await super().resolve(host, *args, **kwargs)
        if not records or not all(public_address(record["host"]) for record in records):
            raise OSError("Non-public destination")
        return records


class PublicReader:
    """Brave's only network path. No system proxy, personal session or caller headers."""

    def __init__(self, submit=None):
        self.submit = submit
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(resolver=PublicResolver(), limit=12, limit_per_host=6),
            cookie_jar=aiohttp.DummyCookieJar(),
            timeout=aiohttp.ClientTimeout(total=10, connect=5),
            trust_env=False,
            auto_decompress=False,
        )
        self.budget = 48 * 1024 * 1024
        self.remaining = 200

    def replenish(self):
        # Only a new user or agent action can grant a fresh loading budget.
        self.remaining = min(self.remaining + 180, 280)
        self.budget = min(self.budget + 36 * 1024 * 1024, 64 * 1024 * 1024)

    async def fetch(self, request):
        url = public_url(request.url, resource=True)
        if (
            not url
            or (request.method != "GET" and not self.submit)
            or request.resource_type
            not in {
                "document",
                "script",
                "stylesheet",
                "font",
                "image",
                "xhr",
                "fetch",
                "other",
            }
        ):
            return None
        if request.is_navigation_request() and request.frame.parent_frame is not None:
            return None
        headers = {
            "User-Agent": request.headers.get("user-agent", "Mozilla/5.0"),
            "Accept": request.headers.get("accept", "*/*"),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "identity",
        }
        # Brave chooses any first-party session cookies in this call's
        # temporary context. A disposable background read never has a session.
        if self.submit and (
            request.is_navigation_request() or urlsplit(request.frame.url).hostname == urlsplit(url).hostname
        ):
            if cookie := await request.header_value("cookie"):
                headers["Cookie"] = cookie
        if request.method != "GET":
            if request.method not in ("POST", "PATCH", "PUT", "DELETE") or not public_url(url):
                return None
            body = request.post_data_buffer or b""
            mime = request.headers.get("content-type", "")
            if len(body) > 65536 or mime.split(";")[0].lower().strip() not in (
                "",
                "application/x-www-form-urlencoded",
                "application/json",
                "text/plain",
            ):
                return None
            if not await self.submit(request, url, body):
                return None
            if mime:
                headers["Content-Type"] = mime
            headers["Origin"] = "https://" + urlsplit(url).netloc
            return await self._get(
                url, headers, request.is_navigation_request(), method=request.method, body=body
            )
        # Playwright only intercepts the first request in a redirect chain.
        # Follow subresource redirects here. For a document, re-navigate in
        # Brave so it retains the correct origin and base for relative links.
        for _ in range(5):
            result = await self._get(url, headers, request.is_navigation_request())
            if not isinstance(result, str) or request.is_navigation_request():
                return result
            url = result
            headers = {k: v for k, v in headers.items() if k != "Cookie"}
        return None

    async def _get(self, url, headers, document, *, method="GET", body=None):
        self.remaining -= 1
        if self.remaining < 0 or self.budget <= 0:
            return None
        options = dict(headers=headers, allow_redirects=False)
        transfer = (
            self.session.get(url, **options)
            if method == "GET"
            else self.session.request(method, url, data=body, **options)
        )
        async with transfer as response:
            allowed = {
                "content-type",
                "content-encoding",
                "content-language",
                "content-security-policy",
                "access-control-allow-origin",
                "cross-origin-resource-policy",
                "x-content-type-options",
            }
            head = {k.lower(): v for k, v in response.headers.items() if k.lower() in allowed}
            if self.submit and (document or method != "GET"):
                # Let the browser enforce expiry, domain, SameSite and HttpOnly.
                cookies = response.headers.getall("Set-Cookie", [])
                if cookies:
                    head["set-cookie"] = "\n".join(cookies)
            if 300 <= response.status < 400:
                if method != "GET" and (not document or response.status not in (301, 302, 303)):
                    return None
                location = response.headers.get("Location")
                if not location:
                    return None
                return public_url(urljoin(url, location), resource=not document) or None
            if "attachment" in response.headers.get("Content-Disposition", "").lower():
                return None
            if (
                document
                and response.status == 200
                and not (
                    response.content_type.startswith(("text/", "image/"))
                    or response.content_type in ("application/xhtml+xml", "application/json")
                )
            ):
                return None
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                self.budget -= len(chunk)
                if self.budget < 0 or len(data) + len(chunk) > 8 * 1024 * 1024:
                    return None
                data.extend(chunk)
            return dict(status=response.status, headers=head, body=bytes(data))

    async def close(self):
        await self.session.close()
