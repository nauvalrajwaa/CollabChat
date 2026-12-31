"""Reads how a model is built, to work out how much GPU memory its context needs."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

# llama-server serves four requests at once, and each keeps its own sliding window.
_WINDOW_SLOTS = 4
_BATCH_TOKENS = 512

# Every n-th layer sees the whole context where the file itself does not say so.
_WINDOW_PATTERNS = {"gemma2": 2, "gemma3": 6, "gemma3n": 5, "gpt-oss": 2, "cohere2": 4}

_SCALARS = {
    **{0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i"},
    **{6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"},
}
_STRING, _ARRAY = 8, 9

# Some models look up extra values for every token in this table. llama.cpp never puts it on the
# GPU: it stays in system memory, or on the disk when it is larger than 4 GiB.
LOOKUP_TABLE = b"per_layer_token_embd.weight"
# Values and bytes per block of each GGUF tensor type.
_BLOCKS = {
    **{0: (1, 4), 1: (1, 2), 30: (1, 2)},  # F32, F16, BF16
    **{2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 20: (32, 18)},
    **{10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210)},
    **{16: (256, 66), 18: (256, 104), 21: (256, 110), 22: (256, 82), 23: (256, 136)},
}


@dataclass(frozen=True)
class ModelShape:
    """The numbers that decide memory use and speed. `full` and `windowed` count cache values."""

    max_context: int
    vocab: int
    embedding: int
    # Cached values per token, in layers that see the whole context.
    full: int
    # The same for layers that see only the last `window` tokens.
    windowed: int = 0
    window: int = 0
    # Share of the weights read for each token; below 1 for mixture-of-experts models.
    active_share: float = 1.0
    # Whether the file holds a LOOKUP_TABLE.
    has_table: bool = False

    @property
    def window_cells(self) -> int:
        """Tokens held by the windowed layers, however long the context is."""
        return self.window * _WINDOW_SLOTS + _BATCH_TOKENS if self.windowed else 0


class _Truncated(Exception):
    """The downloaded part of the file ended."""


class _Reader:
    def __init__(self, data: bytes, pos: int) -> None:
        self.data, self.pos = data, pos

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise _Truncated
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values

    def text(self) -> str:
        (length,) = self.unpack("<Q")
        if self.pos + length > len(self.data):
            raise _Truncated
        raw = self.data[self.pos : self.pos + length]
        self.pos += length
        return raw.decode("utf-8", "replace")

    def value(self, kind: int) -> Any:
        if kind == _STRING:
            return self.text()
        if kind == _ARRAY:
            item, count = self.unpack("<IQ")
            return [self.value(item) for _ in range(count)]
        if kind not in _SCALARS:
            raise ValueError(f"Unknown GGUF value type {kind}.")
        return self.unpack("<" + _SCALARS[kind])[0]


def read_gguf_header(data: bytes) -> dict[str, Any]:
    """Metadata at the start of a GGUF file. `data` may stop anywhere after the model's own keys.

    Of the vocabulary only the size is kept, as ``vocab_size``.
    """
    if data[:4] != b"GGUF":
        raise ValueError("This is not a GGUF file.")
    reader = _Reader(data, 16)
    found: dict[str, Any] = {}
    try:
        (count,) = reader.unpack("<Q")
        for _ in range(count):
            key = reader.text()
            (kind,) = reader.unpack("<I")
            if key == "tokenizer.ggml.tokens" and kind == _ARRAY:
                found["vocab_size"] = reader.unpack("<IQ")[1]
                break
            found[key] = reader.value(kind)
    except _Truncated:
        pass
    return found


def lookup_table_bytes(data: bytes) -> int:
    """Size of the LOOKUP_TABLE, from any part of a GGUF file that lists it; 0 when it does not."""
    at = data.find(struct.pack("<Q", len(LOOKUP_TABLE)) + LOOKUP_TABLE)
    if at < 0:
        return 0
    reader = _Reader(data, at)
    try:
        reader.text()
        (n_dims,) = reader.unpack("<I")
        if n_dims > 4:
            return 0
        dims = reader.unpack(f"<{n_dims}Q")
        (kind,) = reader.unpack("<I")
    except _Truncated:
        return 0
    values, size = _BLOCKS.get(kind, (1, 0))
    return math.prod(dims) // values * size


def _per_layer(value: Any, layers: int) -> list[int]:
    if isinstance(value, list):
        return [int(v) for v in value[:layers]] + [0] * (layers - len(value))
    return [int(value)] * layers


def _active_share(used: Any, total: Any) -> float:
    # Embeddings, attention and shared layers are read for every token.
    return round(0.1 + 0.9 * int(used) / int(total), 3) if used and total else 1.0


def shape_from_gguf(meta: dict[str, Any]) -> ModelShape | None:
    """None when the file lacks the numbers this needs."""
    arch = str(meta.get("general.architecture") or "")

    def get(name: str, default: Any = None) -> Any:
        return meta.get(f"{arch}.{name}", default)

    layers, embedding = get("block_count"), get("embedding_length")
    heads, context = get("attention.head_count"), get("context_length")
    if not (layers and embedding and heads and context):
        return None
    all_heads = _per_layer(heads, layers)
    kv_heads = _per_layer(get("attention.head_count_kv", heads), layers)
    head_size = embedding // max(1, *all_heads)
    key, value = get("attention.key_length", head_size), get("attention.value_length", head_size)
    key_w = get("attention.key_length_swa", key)
    value_w = get("attention.value_length_swa", value)

    window = int(get("attention.sliding_window") or 0)
    pattern = get("attention.sliding_window_pattern", _WINDOW_PATTERNS.get(arch, 0))
    every = int(get("full_attention_interval") or 0)
    # The last layers of some models reuse the cache of earlier ones.
    cached_layers = layers - int(get("attention.shared_kv_layers") or 0)

    # Sparse attention also keeps a search key for each token, some models in two forms.
    index_key = int(get("attention.indexer.key_length") or 0)
    index_key *= 2 if get("attention.compress_ratios") else 1

    full = windowed = 0
    for i in range(cached_layers):
        if every and (i + 1) % every:
            continue  # a recurrent layer: its state does not grow with the context
        if isinstance(pattern, list):
            is_windowed = i < len(pattern) and bool(pattern[i])
        else:
            is_windowed = pattern > 1 and i % pattern < pattern - 1
        if window and is_windowed:
            windowed += kv_heads[i] * (key_w + value_w)
        else:
            full += kv_heads[i] * (key + value) + index_key
    return ModelShape(
        max_context=int(context),
        vocab=int(meta.get("vocab_size") or 150_000),
        embedding=int(embedding),
        full=full,
        windowed=windowed,
        window=window,
        active_share=_active_share(get("expert_used_count"), get("expert_count")),
        has_table=bool(get("embedding_length_per_layer_input")),
    )


def shape_from_config(config: dict[str, Any]) -> ModelShape | None:
    """The same from a Transformers ``config.json``."""
    text = config.get("text_config") or config
    layers, embedding = text.get("num_hidden_layers"), text.get("hidden_size")
    heads, context = text.get("num_attention_heads"), text.get("max_position_embeddings")
    if not (layers and embedding and heads and context):
        return None
    head_size = text.get("head_dim") or embedding // heads
    per_layer = 2 * head_size * (text.get("num_key_value_heads") or heads)
    kinds = text.get("layer_types") or ["full_attention"] * layers
    window = int(text.get("sliding_window") or 0)
    n_windowed = kinds.count("sliding_attention") if window else 0
    n_full = kinds.count("full_attention") + (0 if window else kinds.count("sliding_attention"))
    experts = text.get("num_experts") or text.get("num_local_experts")
    return ModelShape(
        max_context=int(context),
        vocab=int(text.get("vocab_size") or 150_000),
        embedding=int(embedding),
        full=n_full * per_layer,
        windowed=n_windowed * per_layer,
        window=window,
        active_share=_active_share(text.get("num_experts_per_tok"), experts),
    )
