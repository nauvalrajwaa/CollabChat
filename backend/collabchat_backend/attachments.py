"""Files the user attaches to a message, and images a model creates.

Originals are converted on arrival to formats that every engine and provider accepts, with the
tools that macOS ships (sips, afconvert, textutil). Documents are reduced to their text.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import uuid
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.schemas import Attachment, AttachmentKind

logger = logging.getLogger(__name__)

MAX_IMAGE_SIDE = 2048
MAX_DOCUMENT_CHARS = 1_000_000
MAX_BYTES: dict[AttachmentKind, int] = {
    "image": 40_000_000,
    "audio": 100_000_000,
    # Sent as base64 inside the request, so larger ones would mostly fail at the other end.
    "video": 60_000_000,
    "document": 40_000_000,
}
_IMAGE = {"jpg", "jpeg", "png", "gif", "webp", "heic", "heif", "tif", "tiff", "bmp"}
_AUDIO = {"mp3", "wav", "m4a", "aac", "flac", "aif", "aiff", "caf"}
_VIDEO = {"mp4", "mov", "m4v", "webm", "mkv"}
_RICH_TEXT = {"doc", "docx", "rtf", "odt", "html", "htm"}
_MIME = {
    "jpg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "mp4": "video/mp4",
    "m4v": "video/mp4",
    "mov": "video/quicktime",
    "webm": "video/webm",
    "mkv": "video/x-matroska",
    "txt": "text/plain",
}


class AttachmentError(ValueError):
    """The file cannot be used; the message says why."""


def kind_of(name: str) -> AttachmentKind:
    """Classify a file by its extension; anything unknown is tried as a text document."""
    ext = Path(name).suffix.lower().lstrip(".")
    if ext in _IMAGE:
        return "image"
    if ext in _AUDIO:
        return "audio"
    return "video" if ext in _VIDEO else "document"


def file_path(attachment: Attachment) -> Path:
    """Where the converted file is stored."""
    return settings.attachments_dir / attachment.stored_name


def read_base64(attachment: Attachment) -> str:
    return base64.b64encode(file_path(attachment).read_bytes()).decode()


async def _run(*command: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        logger.warning("%s failed: %s", command[0], err.decode("utf-8", "replace")[-400:])
        raise AttachmentError("The file could not be read. It may be damaged.")
    return out.decode("utf-8", "replace")


async def _dimensions(path: Path) -> tuple[int, int]:
    info = await _run("/usr/bin/sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path))
    sides = [int(n) for n in re.findall(r"pixel(?:Width|Height): (\d+)", info)]
    if len(sides) != 2:
        raise AttachmentError("This is not an image that macOS can read.")
    return sides[0], sides[1]


async def image_dimensions(attachment: Attachment) -> tuple[int, int]:
    """Width and height of a stored image."""
    return await _dimensions(file_path(attachment))


async def _convert_image(source: Path, target_base: Path) -> Path:
    sides = await _dimensions(source)
    # PNG keeps screenshots and transparency intact; photos are far smaller as JPEG.
    lossless = source.suffix.lower() in (".png", ".gif", ".bmp")
    target = target_base.with_suffix(".png" if lossless else ".jpg")
    resize = ["-Z", str(MAX_IMAGE_SIDE)] if max(sides) > MAX_IMAGE_SIDE else []
    quality = [] if lossless else ["-s", "formatOptions", "90"]
    await _run(
        "/usr/bin/sips", *resize, "-s", "format", "png" if lossless else "jpeg", *quality,
        str(source), "--out", str(target),
    )  # fmt: skip
    return target


async def _convert_audio(source: Path, target_base: Path) -> Path:
    if source.suffix.lower() == ".mp3":
        return source.rename(target_base.with_suffix(".mp3"))
    target = target_base.with_suffix(".wav")
    # 16 kHz mono is what speech models work with internally.
    await _run(
        "/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
        str(source), str(target),
    )  # fmt: skip
    return target


def pdf_text(source: Path | BinaryIO) -> str:
    """The text of a PDF. Raises AttachmentError if it has none."""
    try:
        with PdfReader(source) as reader:
            text = "\n\n".join(page.extract_text() for page in reader.pages)
    except PyPdfError as exc:
        raise AttachmentError(f"This PDF could not be read: {exc}") from exc
    if not text.strip():
        raise AttachmentError("This PDF has no text, only pictures. Attach its pages as images.")
    return text


async def _extract_text(source: Path, target_base: Path) -> Path:
    ext = source.suffix.lower().lstrip(".")
    if ext == "pdf":
        text = await asyncio.to_thread(pdf_text, source)
    elif ext in _RICH_TEXT:
        text = await _run("/usr/bin/textutil", "-convert", "txt", "-stdout", str(source))
    else:
        raw = source.read_bytes()
        try:
            if b"\0" in raw[:8192]:
                raise UnicodeDecodeError("utf-8", raw, 0, 1, "binary data")
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise AttachmentError("This file type is not supported.") from exc
    if not text.strip():
        raise AttachmentError("This file has no text.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise AttachmentError("This document is too long for a chat.")
    target = target_base.with_suffix(".txt")
    target.write_text(text, encoding="utf-8")
    return target


async def save_upload(name: str, data: bytes) -> Attachment:
    """Convert and store one file from the user. Raises AttachmentError if it is unusable."""
    clean_name = Path(name).name or "file"
    kind = kind_of(clean_name)
    if not data:
        raise AttachmentError("This file is empty.")
    if len(data) > MAX_BYTES[kind]:
        raise AttachmentError(f"The limit for this kind of file is {MAX_BYTES[kind] // 10**6} MB.")

    folder = settings.attachments_dir
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    attachment_id = uuid.uuid4().hex[:16]
    source = folder / f"{attachment_id}.in{Path(clean_name).suffix.lower()}"
    source.write_bytes(data)
    base = folder / attachment_id
    try:
        if kind == "image":
            stored = await _convert_image(source, base)
        elif kind == "audio":
            stored = await _convert_audio(source, base)
        elif kind == "video":
            stored = source.rename(base.with_suffix(source.suffix))
        else:
            stored = await _extract_text(source, base)
    finally:
        source.unlink(missing_ok=True)
    return await _register(attachment_id, clean_name, kind, stored)


async def save_generated_image(data: bytes, prompt: str) -> Attachment:
    """Store an image that a model created."""
    ext = "png" if data.startswith(b"\x89PNG") else "webp" if data[8:12] == b"WEBP" else "jpg"
    folder = settings.attachments_dir
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    attachment_id = uuid.uuid4().hex[:16]
    stored = folder / f"{attachment_id}.{ext}"
    stored.write_bytes(data)
    words = re.sub(r"[^\w\- ]+", "", prompt)[:48].strip() or "image"
    return await _register(attachment_id, f"{words}.{ext}", "image", stored)


async def _register(
    attachment_id: str, name: str, kind: AttachmentKind, stored: Path
) -> Attachment:
    attachment = Attachment(
        id=attachment_id,
        name=name,
        kind=kind,
        mime=_MIME[stored.suffix.lstrip(".")],
        size_bytes=stored.stat().st_size,
        stored_name=stored.name,
    )
    await db.add_attachment(attachment)
    return attachment


async def remove_unused(include_unsent: bool = False) -> None:
    """Delete files whose message was deleted and, at startup, those that were never sent."""
    for attachment in await db.take_unused_attachments(include_unsent):
        file_path(attachment).unlink(missing_ok=True)
