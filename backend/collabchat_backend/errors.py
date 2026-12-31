"""Errors about Colab that the user can act on."""

from __future__ import annotations

from collabchat_backend.schemas import GpuTier


class ColabBridgeError(RuntimeError):
    """Actionable error raised by ColabBridge operations."""


class GpuUnavailableError(ColabBridgeError):
    """Google did not hand out this kind of VM right now, although the request was fine."""

    def __init__(self, gpu: GpuTier, reason: str) -> None:
        self.gpu = gpu
        super().__init__(reason)
