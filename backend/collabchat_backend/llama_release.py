"""Resolve official llama.cpp Linux CUDA builds.

Resolved on the Mac rather than on the VM because Colab VMs share IP addresses and regularly
exhaust GitHub's anonymous API quota.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
_CACHE_SEC = 6 * 3600
_SERVER_RE = re.compile(r"^llama-b\d+-bin-ubuntu-cuda-(\d+)\.(\d+)-x64\.tar\.gz$")

_cache: tuple[float, list[dict[str, Any]]] | None = None


def pick_cuda_builds(release: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair each x64 CUDA server archive in a release with its CUDA runtime archive."""
    assets = {
        str(a.get("name")): {
            "name": a.get("name"),
            "url": a.get("browser_download_url"),
            "size": int(a.get("size") or 0),
        }
        for a in release.get("assets") or []
        if a.get("state", "uploaded") == "uploaded"
    }
    builds = []
    for name, asset in sorted(assets.items()):
        match = _SERVER_RE.match(name)
        if match:
            builds.append(
                {
                    "cuda": [int(match.group(1)), int(match.group(2))],
                    "server": asset,
                    # "cudart-…" holds only NVIDIA libraries, never llama-server itself.
                    "runtime": assets.get(f"cudart-{name}"),
                }
            )
    return builds


async def get_cuda_builds() -> list[dict[str, Any]]:
    """Return builds from the newest release that has them, or [] when GitHub is unreachable."""
    global _cache
    if _cache is not None and time.monotonic() - _cache[0] < _CACHE_SEC:
        return _cache[1]
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            # Releases appear before their assets finish uploading, so look at several.
            resp = await client.get(_RELEASES_URL, params={"per_page": 10})
            resp.raise_for_status()
            releases = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Could not list llama.cpp releases: %s", exc)
        return []
    for release in releases:
        builds = pick_cuda_builds(release)
        if builds:
            _cache = (time.monotonic(), builds)
            return builds
    return []
