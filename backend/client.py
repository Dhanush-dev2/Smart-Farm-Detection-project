"""Lightweight HTTP client for connecting the Streamlit UI to the SFIDS backend.

Uses ``requests`` (already installed in the project venv). Returns result dicts
compatible with ``EventManager.process_image_bytes()`` so existing UI helpers
(``render_result_block``, ``push_result``) work unchanged.
"""
from __future__ import annotations

import base64
from typing import Any

import requests

from detection.image_processing import ImageProcessingError, load_image_from_bytes


class BackendClient:
    """Thin client for the free SFIDS Starlette backend API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str = "",
        timeout: float = 20.0,
    ) -> None:
        self.base_url = str(base_url or "http://localhost:8000").strip().rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.timeout = float(timeout)

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"X-API-Key": self.api_key}
        return {}

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[bool, Any]:
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        try:
            resp = requests.request(
                method,
                self._url(path),
                headers=headers,
                timeout=timeout if timeout is not None else self.timeout,
                **kwargs,
            )
        except requests.exceptions.ConnectionError:
            return False, f"Cannot reach backend at {self.base_url}. Is run_backend.py running?"
        except requests.exceptions.Timeout:
            return False, f"Backend request timed out ({self.base_url})."
        except requests.exceptions.RequestException as exc:
            return False, f"Backend request failed: {exc}"

        try:
            body = resp.json()
        except ValueError:
            body = resp.text

        if resp.status_code == 401:
            return False, "Unauthorized (401). Check your Backend API Key in Settings."
        if resp.status_code >= 400:
            if isinstance(body, dict) and body.get("error"):
                return False, str(body["error"])
            return False, f"Backend returned HTTP {resp.status_code}."
        return True, body

    # ------------------------------------------------------------ endpoints
    def health(self) -> tuple[bool, Any]:
        return self._request_json("GET", "/api/health", timeout=5.0)

    def status(self) -> tuple[bool, Any]:
        return self._request_json("GET", "/api/status", timeout=8.0)

    def list_devices(self) -> tuple[bool, Any]:
        return self._request_json("GET", "/api/devices", timeout=8.0)

    def detect_image_bytes(
        self,
        data: bytes,
        *,
        filename: str = "upload.jpg",
        source: str = "Manual Upload",
        force_save: bool = True,
        include_image: bool = True,
    ) -> dict[str, Any]:
        """POST image bytes to ``/api/detect`` and return an EventManager-like dict."""
        ok, body = self._request_json(
            "POST",
            "/api/detect",
            params={
                "source": source,
                "force_save": str(bool(force_save)).lower(),
                "include_image": str(bool(include_image)).lower(),
            },
            files={"file": (filename, data, "application/octet-stream")},
            timeout=max(self.timeout, 30.0),
        )
        if not ok:
            return self._failure(str(body))

        if not isinstance(body, dict) or not body.get("success"):
            err = body.get("error") if isinstance(body, dict) else "Invalid backend response."
            return self._failure(str(err))

        annotated = None
        b64 = body.get("annotated_image_base64")
        if b64:
            try:
                annotated = load_image_from_bytes(base64.b64decode(b64))
            except (ValueError, ImageProcessingError):
                annotated = None

        return {
            "success": True,
            "error": None,
            "annotated": annotated,
            "original": None,
            "detections": body.get("detections") or [],
            "decision": body.get("decision") or {},
            "inference_ms": body.get("inference_ms", 0.0),
            "event_id": body.get("event_id"),
            "event": body.get("event"),
            "image_path": body.get("image_path"),
            "image_saved": bool(body.get("image_saved")),
            "suppressed": bool(body.get("suppressed")),
            "alert": body.get("alert"),
            "sound_played": bool(body.get("sound_played")),
            "via_backend": True,
        }

    @staticmethod
    def _failure(message: str) -> dict[str, Any]:
        return {
            "success": False,
            "error": message,
            "annotated": None,
            "original": None,
            "detections": [],
            "decision": None,
            "inference_ms": 0.0,
            "event_id": None,
            "event": None,
            "image_path": None,
            "image_saved": False,
            "suppressed": False,
            "alert": None,
            "sound_played": False,
            "via_backend": True,
        }
