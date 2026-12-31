"""Web search and page reading for the model that answers in a chat.

Both run on this Mac and need no API key. What a page says goes to the model, so a page could
try to give it orders. The tools therefore cannot reach this Mac or its network, and open only
addresses that the user or a search brought up: a page cannot make the model send chat text to
an address of its choice.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any
from urllib.parse import urljoin

import httpx
import lxml.html
from lxml import etree

from collabchat_backend.attachments import AttachmentError, pdf_text
from collabchat_backend.schemas import ToolStep, WebSource

SEARCH = "web_search"
OPEN = "open_page"

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": SEARCH,
        "description": (
            "Search the web. Returns titles, addresses and short excerpts. Use it for current "
            "facts, prices, news, and anything you are not sure about."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A few search words"},
                "recent": {
                    "type": "string",
                    "enum": ["day", "week", "month", "year"],
                    "description": "Only results from this last period. Leave out for all.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": OPEN,
        "description": (
            "Read a web page or PDF as text. Takes an address from the user, from a search "
            "result, or from a page you opened."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The full address"},
                "start": {
                    "type": "integer",
                    "description": "Character to start from, to continue a long page",
                },
            },
            "required": ["url"],
        },
    },
)

MAX_STEPS = 12
_RESULTS = 6
_MAX_BYTES = 8_000_000
_MAX_REDIRECTS = 5
_MAX_PAGE_CHARS = 20_000
# Less room than this is not worth a search.
MIN_ROOM_CHARS = 1500
_MAX_LINKS = 25
_TIMEOUT = httpx.Timeout(15.0)
_USER_AGENT = "Mozilla/5.0 (Macintosh; compatible; CollabChat/1.0)"
_ADDRESS = re.compile(r"(?:https?://)?((?:[\w-]+\.)+[a-z]{2,})(?::\d+)?(?:/[^\s<>\"')\]]*)?", re.I)

_SKIPPED = "script style noscript template svg nav footer aside form iframe button select dialog"
_BLOCKS = frozenset(
    [
        "address",
        "article",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "thead",
        "tr",
        "ul",
    ]
)


class WebToolError(RuntimeError):
    """A search or page failed; the text tells the model, and the user, why."""


# ----------------------------------------------------------------------
# Fetching
# ----------------------------------------------------------------------


def is_public(address: str) -> bool:
    """Whether an IP address is on the internet, and not on this Mac or its network."""
    ip = ipaddress.ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast


async def _public_address(host: str) -> str:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise WebToolError(f"The address {host} does not exist or cannot be reached.") from exc
    addresses = [str(info[4][0]) for info in found]
    if not addresses or not all(is_public(a) for a in addresses):
        raise WebToolError("Only pages on the public internet can be opened.")
    # Many networks have no IPv6 route, although names resolve to it.
    return min(addresses, key=lambda a: ":" in a)


async def fetch(url: str) -> tuple[str, str, bytes]:
    """Download a public page; returns its final address, content type and body."""
    async with httpx.AsyncClient(timeout=_TIMEOUT, trust_env=False) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            try:
                target = httpx.URL(url)
            except httpx.InvalidURL as exc:
                raise WebToolError("This is not a valid address.") from exc
            if target.scheme not in ("http", "https") or target.port not in (None, 80, 443):
                raise WebToolError("Only ordinary web addresses can be opened.")
            # Connects to the address that was checked, since a name can resolve differently later.
            address = await _public_address(target.host)
            headers = {"Host": target.netloc.decode(), "User-Agent": _USER_AGENT}
            try:
                async with client.stream(
                    "GET",
                    target.copy_with(host=address),
                    headers=headers,
                    extensions={"sni_hostname": target.raw_host.decode()},
                ) as resp:
                    if resp.has_redirect_location:
                        url = urljoin(url, resp.headers["location"])
                        continue
                    if resp.status_code >= 400:
                        raise WebToolError(f"The site answered with error {resp.status_code}.")
                    body = bytearray()
                    async for chunk in resp.aiter_bytes():
                        body += chunk
                        if len(body) > _MAX_BYTES:
                            raise WebToolError("This page is too large to read.")
                    return url, resp.headers.get("content-type", ""), bytes(body)
            except httpx.HTTPError as exc:
                raise WebToolError(f"{target.host} did not answer.") from exc
    raise WebToolError("This address keeps redirecting.")


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    links: tuple[WebSource, ...] = ()


def _main_part(root: Any) -> Any:
    """The part of a page that holds its content; all of it when that is not marked clearly."""
    for path in ("//main", "//*[@role='main']", "//article"):
        found = root.xpath(path)
        if len(found) == 1 and len(found[0].text_content().strip()) >= 200:
            return found[0]
    return root


def _is_menu(node: Any) -> bool:
    """Whether a list is only short links, such as sections or languages, and not headlines."""
    links = [" ".join(a.text_content().split()) for a in node.iter("a")]
    linked = sum(map(len, links))
    return (
        len(links) >= 8
        and linked < 25 * len(links)
        and linked >= 0.8 * len("".join(node.text_content().split()))
    )


def _collect(node: Any, out: list[str]) -> None:
    tag = node.tag if isinstance(node.tag, str) else ""
    if tag in _BLOCKS:
        out.append("\n")
    if tag in ("h1", "h2", "h3", "h4"):
        out.append("#" * int(tag[1]) + " ")
    elif tag == "li":
        out.append("- ")
    if tag:  # not a comment
        out.append(re.sub(r"\s+", " ", node.text or ""))
        for child in node:
            _collect(child, out)
    if tag in ("td", "th"):
        out.append(" | ")
    if tag in _BLOCKS:
        out.append("\n")
    out.append(re.sub(r"\s+", " ", node.tail or ""))


def read_html(url: str, body: bytes, charset: str | None) -> Page:
    """Reduce an HTML page to its title, text and links."""
    try:
        parser = lxml.html.HTMLParser(encoding=charset, huge_tree=False)
        root = lxml.html.document_fromstring(body, parser=parser)
    except (etree.ParserError, etree.XMLSyntaxError, LookupError, ValueError) as exc:
        raise WebToolError("This page could not be read.") from exc
    title = " ".join((root.findtext(".//title") or "").split())
    for node in root.xpath("|".join(f"//{tag}" for tag in _SKIPPED.split())):
        if node.getparent() is not None:
            node.drop_tree()
    part = _main_part(root)
    for node in [n for n in part.iter("ul", "ol") if n is not part and _is_menu(n)]:
        if node.getparent() is not None:
            node.drop_tree()
    pieces: list[str] = []
    try:
        _collect(part, pieces)
    except RecursionError:  # absurdly deep nesting
        pieces = [part.text_content()]
    lines = (re.sub(r" {2,}", " ", line).strip() for line in "".join(pieces).split("\n"))
    text = "\n".join(line for line in lines if line not in ("", "-", "|"))

    links: dict[str, WebSource] = {}
    for anchor in part.iter("a"):
        label = " ".join(anchor.text_content().split())
        try:
            address = urljoin(url, anchor.get("href") or "").split("#")[0]
        except ValueError:
            continue
        # Short labels are mostly menus and buttons.
        if len(label) >= 12 and re.match(r"https?://", address) and len(address) <= 300:
            links.setdefault(address, WebSource(title=label[:120], url=address))
    links.pop(url, None)
    return Page(url, title, text, tuple(links.values())[:_MAX_LINKS])


def _read(url: str, content_type: str, body: bytes) -> Page:
    kind = content_type.split(";")[0].strip().lower()
    charset = httpx.Headers({"content-type": content_type})
    encoding = httpx.Response(200, headers=charset).charset_encoding
    if kind == "application/pdf" or body.startswith(b"%PDF-"):
        try:
            return Page(url, url.rsplit("/", 1)[-1], pdf_text(BytesIO(body)))
        except AttachmentError as exc:
            raise WebToolError(str(exc)) from exc
    if kind in ("text/html", "application/xhtml+xml", ""):
        page = read_html(url, body, encoding)
        if not page.text:
            raise WebToolError("This page shows nothing without a full browser.")
        return page
    if kind.startswith("text/") or kind.endswith(("json", "xml")):
        try:
            return Page(url, url, body.decode(encoding or "utf-8", "replace"))
        except LookupError:
            return Page(url, url, body.decode("utf-8", "replace"))
    raise WebToolError(f"This is not a text page but {kind}.")


def _search(query: str, recent: str | None) -> list[WebSource]:
    # Loading the search library takes a moment, and most runs of the app never need it.
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    limit = {"day": "d", "week": "w", "month": "m", "year": "y"}.get(recent or "")
    try:
        found = DDGS(timeout=10).text(query, max_results=_RESULTS, timelimit=limit)
    except DDGSException as exc:
        if "No results" in str(exc):
            return []
        raise WebToolError("The search engines did not answer. Try again in a moment.") from exc
    return [
        WebSource(title=r["title"], url=r["href"], excerpt=r.get("body") or "")
        for r in found
        if re.match(r"https?://", r.get("href") or "")
    ]


# ----------------------------------------------------------------------
# One answer's use of the web
# ----------------------------------------------------------------------


def _same(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.strip().lower()).split("#")[0].rstrip("/")


@dataclass
class WebSession:
    """Runs the tools for one answer and keeps what they return within the model's memory."""

    room_chars: int
    known: set[str] = field(default_factory=set)
    hosts: set[str] = field(default_factory=set)
    steps: list[ToolStep] = field(default_factory=list)

    def allow_text(self, text: str) -> None:
        """Let the model open what the user wrote: an address, or anything on a named site."""
        for match in _ADDRESS.finditer(text):
            self.hosts.add(match[1].lower().removeprefix("www."))

    def allow_sources(self, sources: list[WebSource]) -> None:
        self.known.update(_same(s.url) for s in sources)

    def _may_open(self, url: str) -> bool:
        host = _same(url).split("/")[0].split(":")[0]
        return _same(url) in self.known or any(
            host == h or host.endswith(f".{h}") for h in self.hosts
        )

    @property
    def finished(self) -> bool:
        """Whether the model should answer now, with what it has."""
        return len(self.steps) >= MAX_STEPS or self.room_chars < MIN_ROOM_CHARS

    @staticmethod
    def plan(name: str, arguments: str) -> tuple[ToolStep, dict[str, Any]]:
        """Read a call of the model; the step says what it is about to do."""
        try:
            args = json.loads(arguments or "{}")
        except ValueError:
            args = None
        if name not in (SEARCH, OPEN):
            return ToolStep(tool=name[:60], error=f"There is no tool called {name[:60]}."), {}
        key = "query" if name == SEARCH else "url"
        value = args.get(key) if isinstance(args, dict) else None
        if not isinstance(value, str) or not value.strip():
            return ToolStep(tool=name, error=f"The {key} is missing."), {}
        return ToolStep(tool=name, input=value.strip()[:2000]), args

    async def run(self, step: ToolStep, args: dict[str, Any]) -> str:
        """Carry out a planned step, complete it, and return the text for the model."""
        try:
            if step.error:
                raise WebToolError(step.error)
            if self.finished:
                raise WebToolError("No more searches or pages. Answer with what you have.")
            work = self._run_search if step.tool == SEARCH else self._run_open
            text = await work(step, args)
        except WebToolError as exc:
            step.error = str(exc)
            text = f"Error: {exc}"
        self.steps.append(step)
        self.room_chars -= len(text)
        if self.finished and not step.error:
            text += "\n\n[That was the last tool call. Answer now with what you have.]"
        return text

    async def _run_search(self, step: ToolStep, args: dict[str, Any]) -> str:
        recent = args.get("recent")
        found = await asyncio.to_thread(
            _search, step.input, recent if isinstance(recent, str) else None
        )
        if not found:
            return "No results. Try other words."
        self.allow_sources(found)
        # The excerpts are for the model only; the chat keeps titles and addresses.
        step.sources = [WebSource(title=s.title, url=s.url) for s in found]
        text = "\n\n".join(f"{s.title}\n{s.url}\n{s.excerpt[:400]}" for s in found)
        return text[: self.room_chars]

    async def _run_open(self, step: ToolStep, args: dict[str, Any]) -> str:
        url = step.input if re.match(r"https?://", step.input, re.I) else f"https://{step.input}"
        if not self._may_open(url):
            raise WebToolError(
                "Only pages from a search or from the user's message can be opened. "
                "Search for it first."
            )
        final, content_type, body = await fetch(url)
        page = await asyncio.to_thread(_read, final, content_type, body)
        step.sources = [WebSource(title=page.title or final, url=final)]
        self.allow_sources([*step.sources, *page.links])

        limit = min(_MAX_PAGE_CHARS, max(MIN_ROOM_CHARS, self.room_chars // 3))
        start = args.get("start")
        start = max(0, start) if isinstance(start, int) else 0
        text = page.text[start : start + limit]
        parts = [f"{page.title}\n{final}", text or "The page ends before this point."]
        rest = len(page.text) - start - len(text)
        if rest > 0:
            parts.append(f"[{rest} more characters. Continue with start={start + len(text)}.]")
        links = [f"- {link.title}: {link.url}" for link in page.links]
        while links and sum(map(len, links)) > limit // 4:
            links.pop()
        if links and start == 0:
            parts.append("Links on this page:\n" + "\n".join(links))
        return "\n\n".join(parts)
