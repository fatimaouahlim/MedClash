"""Python Flet Service control for native Android Google ML Kit Text Recognition (bundled)."""

from __future__ import annotations

from typing import Any

from flet.controls.base_control import control
from flet.controls.services.service import Service

__all__ = ["MLKitOCRService"]


@control("MLKitOCRService")
class MLKitOCRService(Service):
    """Bridge to the bundled Google ML Kit Latin text recognizer on Android.

    Uses the bundled artifact ``com.google.mlkit:text-recognition:16.0.1`` so
    text recognition works offline on first launch without downloading a model.
    """

    async def is_bundled_model_ready(self) -> dict[str, Any]:
        """Return whether the native bundled ML Kit recognizer is available."""
        result = await self._invoke_method("is_bundled_model_ready")
        return dict(result) if isinstance(result, dict) else {"ok": False}

    async def capture_image(self) -> dict[str, Any]:
        """Open the native Android camera, save a temp photo, and return its path."""
        result = await self._invoke_method("capture_image")
        return dict(result) if isinstance(result, dict) else {"ok": False, "path": None}

    async def recognize_text(self, image_path: str) -> dict[str, Any]:
        """Run offline bundled ML Kit OCR on a local image file path."""
        result = await self._invoke_method(
            "recognize_text",
            {"image_path": str(image_path)},
        )
        return dict(result) if isinstance(result, dict) else {"ok": False, "text": ""}
