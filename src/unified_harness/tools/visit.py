from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import os
import socket
from urllib import request
from urllib.parse import quote, urlparse, urlsplit, urlunsplit

from unified_harness.runtime.tool_registry import Tool


def _ascii_url(url: str) -> str:
    """Encode an IRI as an ASCII URL suitable for urllib and Jina Reader."""
    parts = urlsplit(url)
    hostname = parts.hostname
    if not hostname:
        raise ValueError("url has no hostname")
    ascii_host = hostname.encode("idna").decode("ascii")
    if ":" in ascii_host and not ascii_host.startswith("["):
        ascii_host = f"[{ascii_host}]"
    userinfo = ""
    if parts.username is not None:
        userinfo = quote(parts.username, safe="-._~")
        if parts.password is not None:
            userinfo += ":" + quote(parts.password, safe="-._~")
        userinfo += "@"
    port = f":{parts.port}" if parts.port is not None else ""
    netloc = f"{userinfo}{ascii_host}{port}"
    path = quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    query = quote(parts.query, safe="=&?/:;+,%@!$'()*[]-._~")
    fragment = quote(parts.fragment, safe="=&?/:;+,%@!$'()*[]-._~")
    return urlunsplit((parts.scheme, netloc, path, query, fragment))


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


def _reject_private_host(url: str) -> None:
    hostname = urlparse(url).hostname
    if not hostname:
        raise ValueError("url has no hostname")
    for result in socket.getaddrinfo(hostname, None):
        address = ipaddress.ip_address(result[4][0])
        if not address.is_global:
            raise ValueError(f"private or non-global network address is blocked: {hostname}")


def _reject_explicit_private_target(url: str) -> None:
    """Block explicit local targets without resolving remote-reader URLs locally."""
    hostname = urlparse(url).hostname
    if not hostname:
        raise ValueError("url has no hostname")
    lowered = hostname.rstrip(".").casefold()
    if lowered == "localhost" or lowered.endswith(".localhost"):
        raise ValueError(f"private or non-global network address is blocked: {hostname}")
    try:
        address = ipaddress.ip_address(lowered)
    except ValueError:
        return
    if not address.is_global:
        raise ValueError(f"private or non-global network address is blocked: {hostname}")


class _SafeRedirectHandler(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _reject_private_host(newurl)
        return super().redirect_request(req, fp, code, msg, headers, _ascii_url(newurl))


def visit_tool(
    *,
    provider: str = "direct",
    endpoint: str = "https://r.jina.ai",
    api_key_env: str = "JINA_API_KEY",
    user_agent: str = "UnifiedResearchHarness/0.1",
    max_chars_limit: int = 100_000,
    max_download_bytes: int = 2_000_000,
    allow_private_networks: bool = False,
) -> Tool:
    if provider not in {"direct", "jina"}:
        raise ValueError(f"unsupported visit provider: {provider}")
    max_chars_limit = max(1_000, int(max_chars_limit))
    max_download_bytes = max(10_000, int(max_download_bytes))

    def visit(url: str, max_chars: int = 20_000, _timeout: float | None = None) -> dict:
        if not url.startswith(("http://", "https://")):
            raise ValueError("url must use http or https")
        if not allow_private_networks:
            if provider == "jina":
                # Jina performs the fetch remotely. Local DNS may intentionally
                # return a proxy Fake-IP, so only reject explicit local targets.
                _reject_explicit_private_target(url)
            else:
                _reject_private_host(url)
        limit = max(1_000, min(int(max_chars), max_chars_limit))
        ascii_url = _ascii_url(url)
        if provider == "jina":
            api_key = os.getenv(api_key_env, "")
            if not api_key:
                raise RuntimeError(f"{api_key_env} is required for the Jina visit tool")
            fetch_url = f"{endpoint.rstrip('/')}/{ascii_url}"
            req = request.Request(
                fetch_url,
                headers={
                    "Accept": "text/markdown",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": user_agent,
                },
            )
            response_context = request.urlopen(req, timeout=_timeout)
        else:
            req = request.Request(ascii_url, headers={"User-Agent": user_agent})
            opener = request.build_opener() if allow_private_networks else request.build_opener(_SafeRedirectHandler())
            response_context = opener.open(req, timeout=_timeout)

        with response_context as response:
            content_type = response.headers.get_content_type()
            raw = response.read(min(max_download_bytes, max(1_000, limit * 4)))
            charset = response.headers.get_content_charset() or "utf-8"
        text = raw.decode(charset, errors="replace")
        if content_type == "text/html":
            parser = _TextExtractor()
            parser.feed(text)
            text = "\n".join(parser.parts)
        return {"url": url, "content_type": content_type, "content": text[:limit], "truncated": len(text) > limit}

    return Tool(
        name="visit",
        description=(
            "Fetch a web page through Jina Reader and return readable text."
            if provider == "jina"
            else "Fetch a web page and return readable text."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_chars": {"type": "integer", "minimum": 1000, "maximum": max_chars_limit, "default": min(20000, max_chars_limit)},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        handler=visit,
    )
