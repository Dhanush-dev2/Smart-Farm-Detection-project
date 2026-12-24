"""Starlette ASGI backend server for SFIDS (free, offline-first, zero new deps).

Run locally:
    python run_backend.py
or directly with uvicorn:
    uvicorn backend.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import anyio
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
)
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from database.db import CATEGORY_FILTERS, Database, DatabaseError
from core.event_manager import EventManager
from detection.classification import register_animal_class, supported_categories
from utils.config import ALERT_SOUNDS, SETTING_SCHEMA, get_alert_sound_path
from .auth import is_request_authorized, is_websocket_authorized
from .config import BackendConfig
from .openapi import build_openapi_spec, render_docs_html
from .schemas import (
    ValidationError,
    parse_bool_param,
    parse_int_param,
    serialize_event,
    validate_date_str,
    validate_settings_patch,
)
from .service import BackendService


def _get_service(request: Request) -> BackendService:
    return request.app.state.service


def _unauthorized() -> JSONResponse:
    return JSONResponse(
        {"error": "Unauthorized. Provide a valid X-API-Key or Bearer token."},
        status_code=401,
    )


def _require_auth(request: Request) -> JSONResponse | None:
    svc = _get_service(request)
    if not is_request_authorized(request, svc.config.api_key):
        return _unauthorized()
    return None


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else ""


async def _read_image_upload(request: Request, max_bytes: int) -> tuple[bytes, str]:
    """Accept either multipart/form-data ('file'/'image') or raw image bytes."""
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file") or form.get("image")
        if upload is None or not hasattr(upload, "read"):
            raise ValidationError(
                "Multipart upload must include an image field named 'file' or 'image'."
            )
        data = await upload.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValidationError(
                f"Uploaded image exceeds max size of {max_bytes // (1024 * 1024)} MB."
            )
        if not data:
            raise ValidationError("Uploaded image file is empty.")
        filename = getattr(upload, "filename", None) or "upload.jpg"
        return data, filename

    if content_type.startswith("image/") or content_type == "application/octet-stream":
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                raise ValidationError(
                    f"Image body exceeds max size of {max_bytes // (1024 * 1024)} MB."
                )
            chunks.append(chunk)
        data = b"".join(chunks)
        if not data:
            raise ValidationError("Request body is empty.")
        ext = "png" if "png" in content_type else "jpg"
        return data, f"raw_upload.{ext}"

    raise ValidationError(
        "Unsupported Content-Type. Send multipart/form-data (field 'file') "
        "or raw image/jpeg / image/png bytes."
    )


async def _read_json_body(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise ValidationError(f"Invalid JSON body: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValidationError("JSON body must be an object.")
    return payload


# ------------------------------------------------------------------ handlers
async def root(request: Request) -> Response:
    svc = _get_service(request)
    return JSONResponse(
        {
            "service": "SFIDS Backend API",
            "version": svc.config.version,
            "docs": "/docs",
            "openapi": "/openapi.json",
            "health": "/api/health",
            "websocket": "/ws/events",
        }
    )


async def docs_page(request: Request) -> Response:
    svc = _get_service(request)
    return HTMLResponse(render_docs_html(svc.config.version))


async def openapi_json(request: Request) -> Response:
    svc = _get_service(request)
    return JSONResponse(build_openapi_spec(svc.config.version))


async def health(request: Request) -> Response:
    svc = _get_service(request)
    data = await anyio.to_thread.run_sync(svc.health)
    return JSONResponse(data, status_code=200 if data["db_ok"] else 503)


async def status(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    data = await anyio.to_thread.run_sync(svc.status)
    return JSONResponse(data)


async def detect(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    params = request.query_params
    try:
        data, filename = await _read_image_upload(request, svc.config.max_upload_bytes)
        source = (params.get("source") or "API Upload").strip()[:120] or "API Upload"
        force_save = parse_bool_param(params.get("force_save"), default=True)
        include_image = parse_bool_param(params.get("include_image"), default=False)
        trigger_alert = (
            parse_bool_param(params.get("trigger_alert"))
            if "trigger_alert" in params
            else None
        )
    except ValidationError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)

    result = await anyio.to_thread.run_sync(
        lambda: svc.detect_image_bytes(
            data,
            source=source,
            force_save=force_save,
            trigger_alert=trigger_alert,
            include_annotated_b64=include_image,
            filename=filename,
        )
    )

    if not result.get("success"):
        return JSONResponse(result, status_code=400)

    if result.get("event") is not None:
        await svc.broadcaster.broadcast(
            {
                "type": "detection_event",
                "event": result["event"],
                "alert": result.get("alert"),
                "detections": result.get("detections", []),
            }
        )

    return JSONResponse(result)


async def detect_annotated(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    params = request.query_params
    try:
        data, _filename = await _read_image_upload(request, svc.config.max_upload_bytes)
        source = (params.get("source") or "API Upload").strip()[:120] or "API Upload"
        force_save = parse_bool_param(params.get("force_save"), default=True)
    except ValidationError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)

    ok, jpeg, meta = await anyio.to_thread.run_sync(
        lambda: svc.detect_image_annotated_jpeg(
            data, source=source, force_save=force_save
        )
    )
    if not ok or jpeg is None:
        return JSONResponse({"success": False, "error": meta.get("error")}, status_code=400)

    headers = {
        "X-SFIDS-Event-Type": str(meta.get("event_type", "")),
        "X-SFIDS-Detection-Status": str(meta.get("detection_status", "")),
        "X-SFIDS-Object-Count": str(meta.get("object_count", 0)),
        "X-SFIDS-Suppressed": str(meta.get("suppressed", False)).lower(),
        "X-SFIDS-Inference-Ms": str(meta.get("inference_ms", 0.0)),
    }
    if meta.get("event_id") is not None:
        headers["X-SFIDS-Event-Id"] = str(meta["event_id"])
    return Response(content=jpeg, media_type="image/jpeg", headers=headers)


async def list_events(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    params = request.query_params
    try:
        category = (params.get("category") or "all").strip().lower()
        if category not in CATEGORY_FILTERS:
            allowed = ", ".join(sorted(CATEGORY_FILTERS))
            raise ValidationError(f"Invalid category '{category}'. Use one of: {allowed}.")
        date_from = validate_date_str(params.get("date_from"), "date_from")
        date_to = validate_date_str(params.get("date_to"), "date_to")
        limit = parse_int_param(params.get("limit"), "limit", default=50, minimum=1, maximum=500)
        offset = parse_int_param(params.get("offset"), "offset", default=0, minimum=0, maximum=100000)
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    def _query():
        all_rows = svc.db.get_events(
            category=category, date_from=date_from, date_to=date_to, limit=None
        )
        total = len(all_rows)
        sliced = all_rows[offset : offset + limit]
        return total, [serialize_event(r) for r in sliced]

    total, items = await anyio.to_thread.run_sync(_query)
    return JSONResponse(
        {
            "total": total,
            "limit": limit,
            "offset": offset,
            "count": len(items),
            "events": items,
        }
    )


async def get_event(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    try:
        event_id = int(request.path_params["event_id"])
    except (ValueError, KeyError):
        return JSONResponse({"error": "Invalid event_id."}, status_code=400)

    record = await anyio.to_thread.run_sync(svc.db.get_event, event_id)
    if record is None:
        return JSONResponse({"error": f"Event {event_id} not found."}, status_code=404)
    return JSONResponse(serialize_event(record))


async def get_event_image(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    try:
        event_id = int(request.path_params["event_id"])
    except (ValueError, KeyError):
        return JSONResponse({"error": "Invalid event_id."}, status_code=400)

    record = await anyio.to_thread.run_sync(svc.db.get_event, event_id)
    if record is None:
        return JSONResponse({"error": f"Event {event_id} not found."}, status_code=404)
    if not record.image_path:
        return JSONResponse({"error": "Event has no saved image."}, status_code=404)

    img_path = await anyio.to_thread.run_sync(svc.resolve_safe_image_path, record.image_path)
    if img_path is None:
        return JSONResponse({"error": "Image file not found on disk."}, status_code=404)

    suffix = img_path.suffix.lower()
    media_type = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(suffix, "image/jpeg")
    return FileResponse(str(img_path), media_type=media_type)


async def delete_event(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    try:
        event_id = int(request.path_params["event_id"])
        delete_file = parse_bool_param(request.query_params.get("delete_file"), default=False)
    except (ValueError, KeyError, ValidationError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    def _delete():
        record = svc.db.get_event(event_id)
        if record is None:
            return None, False
        deleted = svc.db.delete_event(event_id)
        file_removed = False
        if deleted and delete_file and record.image_path:
            img_path = svc.resolve_safe_image_path(record.image_path)
            if img_path is not None:
                try:
                    img_path.unlink()
                    file_removed = True
                except OSError:
                    pass
        return deleted, file_removed

    deleted, file_removed = await anyio.to_thread.run_sync(_delete)
    if deleted is None:
        return JSONResponse({"error": f"Event {event_id} not found."}, status_code=404)
    return JSONResponse(
        {"deleted": bool(deleted), "event_id": event_id, "file_removed": file_removed}
    )


async def clear_events(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    try:
        confirm = parse_bool_param(request.query_params.get("confirm"), default=False)
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not confirm:
        return JSONResponse(
            {"error": "Add ?confirm=true to delete all detection events."},
            status_code=400,
        )
    svc = _get_service(request)
    count = await anyio.to_thread.run_sync(svc.db.clear_events)
    return JSONResponse({"deleted_count": count})


async def stats(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    data = await anyio.to_thread.run_sync(svc.get_rich_stats)
    return JSONResponse(data)


async def get_settings(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    settings = await anyio.to_thread.run_sync(svc.db.get_all_settings)
    return JSONResponse({"settings": settings, "schema": SETTING_SCHEMA})


async def patch_settings(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    try:
        payload = await _read_json_body(request)
        updates = validate_settings_patch(payload)
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    def _save():
        for key, value in updates.items():
            svc.db.set_setting(key, value)
        if "cooldown_seconds" in updates:
            svc.event_manager.decision_engine.set_cooldown(float(updates["cooldown_seconds"]))
        return svc.db.get_all_settings()

    updated = await anyio.to_thread.run_sync(_save)
    return JSONResponse({"updated": updates, "settings": updated})


async def get_categories(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    return JSONResponse(supported_categories())


async def add_animal_category(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    try:
        payload = await _read_json_body(request)
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    label = str(payload.get("label", "")).strip().lower()
    if not label or len(label) > 40:
        return JSONResponse(
            {"error": "Field 'label' must be a non-empty string (max 40 chars)."},
            status_code=400,
        )
    register_animal_class(label)
    return JSONResponse({"added": label, "categories": supported_categories()})


async def model_status(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    return JSONResponse(svc.event_manager.detector.status())


async def model_load(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    allow_download = False
    raw = await request.body()
    if raw:
        try:
            payload = await _read_json_body(request)
            allow_download = parse_bool_param(payload.get("download"), default=False)
        except ValidationError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    loaded = await anyio.to_thread.run_sync(
        lambda: svc.event_manager.detector.load(allow_download=allow_download)
    )
    info = svc.event_manager.detector.status()
    return JSONResponse({"ok": bool(loaded), "model": info}, status_code=200 if loaded else 503)


async def list_alert_sounds(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    sounds = []
    for key, meta in ALERT_SOUNDS.items():
        path = get_alert_sound_path(key)
        sounds.append(
            {
                "name": key,
                "label": meta["label"],
                "description": meta["description"],
                "available": path.exists(),
                "url": f"/api/alerts/sounds/{key}",
            }
        )
    return JSONResponse({"sounds": sounds})


async def get_alert_sound(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    name = request.path_params.get("name", "")
    if name not in ALERT_SOUNDS:
        return JSONResponse({"error": f"Unknown alert sound '{name}'."}, status_code=404)
    path = get_alert_sound_path(name)
    if not path.exists():
        return JSONResponse({"error": "Sound file not available."}, status_code=404)
    return FileResponse(str(path), media_type="audio/wav")


# ----------------------------------------------------------- ESP32 devices
async def list_devices(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    devices = await anyio.to_thread.run_sync(svc.list_devices)
    return JSONResponse({"count": len(devices), "devices": devices})


async def device_heartbeat(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    try:
        payload = await _read_json_body(request)
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    device_id = str(payload.get("device_id", "")).strip()[:80]
    if not device_id:
        return JSONResponse({"error": "Field 'device_id' is required."}, status_code=400)
    rssi = payload.get("rssi")
    try:
        rssi_val = int(rssi) if rssi is not None else None
    except (TypeError, ValueError):
        return JSONResponse({"error": "Field 'rssi' must be an integer."}, status_code=400)

    device = await anyio.to_thread.run_sync(
        lambda: svc.record_device_heartbeat(
            device_id,
            name=str(payload.get("name", "")).strip()[:80],
            ip_address=str(payload.get("ip", "")).strip()[:64] or _client_ip(request),
            firmware=str(payload.get("firmware", "")).strip()[:64],
            rssi=rssi_val,
        )
    )
    return JSONResponse({"status": "ok", "device": device})


async def device_motion(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    try:
        payload = await _read_json_body(request)
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    device_id = str(payload.get("device_id", "")).strip()[:80]
    if not device_id:
        return JSONResponse({"error": "Field 'device_id' is required."}, status_code=400)
    rssi = payload.get("rssi")
    try:
        rssi_val = int(rssi) if rssi is not None else None
    except (TypeError, ValueError):
        return JSONResponse({"error": "Field 'rssi' must be an integer."}, status_code=400)

    device = await anyio.to_thread.run_sync(
        lambda: svc.record_device_heartbeat(
            device_id,
            name=str(payload.get("name", "")).strip()[:80],
            ip_address=str(payload.get("ip", "")).strip()[:64] or _client_ip(request),
            firmware=str(payload.get("firmware", "")).strip()[:64],
            rssi=rssi_val,
            motion=True,
        )
    )
    await svc.broadcaster.broadcast(
        {
            "type": "pir_motion",
            "device": device,
            "note": str(payload.get("note", "")).strip()[:200],
        }
    )
    return JSONResponse({"status": "ok", "device": device})


async def device_upload(request: Request) -> Response:
    if (err := _require_auth(request)) is not None:
        return err
    svc = _get_service(request)
    params = request.query_params
    device_id = (
        params.get("device_id") or request.headers.get("x-device-id") or "esp32-unknown"
    ).strip()[:80]
    source = f"ESP32-CAM ({device_id})"

    try:
        data, filename = await _read_image_upload(request, svc.config.max_upload_bytes)
        force_save = parse_bool_param(params.get("force_save"), default=True)
    except ValidationError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)

    result = await anyio.to_thread.run_sync(
        lambda: svc.detect_image_bytes(
            data,
            source=source,
            force_save=force_save,
            filename=filename,
        )
    )
    device = await anyio.to_thread.run_sync(
        lambda: svc.record_device_heartbeat(
            device_id,
            ip_address=_client_ip(request),
            motion=True,
            upload=True,
            event_id=result.get("event_id"),
        )
    )
    result["device"] = device

    if not result.get("success"):
        return JSONResponse(result, status_code=400)

    if result.get("event") is not None:
        await svc.broadcaster.broadcast(
            {
                "type": "detection_event",
                "event": result["event"],
                "alert": result.get("alert"),
                "detections": result.get("detections", []),
                "device": device,
            }
        )
    return JSONResponse(result)


# --------------------------------------------------------------- WebSocket
async def ws_events(websocket: WebSocket) -> None:
    svc: BackendService = websocket.app.state.service
    if not is_websocket_authorized(websocket, svc.config.api_key):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    await svc.broadcaster.connect(websocket)
    try:
        await websocket.send_json(
            {
                "type": "connected",
                "service": "SFIDS Backend API",
                "version": svc.config.version,
            }
        )
        while True:
            text = await websocket.receive_text()
            if text.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        await svc.broadcaster.disconnect(websocket)


# ----------------------------------------------------------------- factory
def create_app(
    config: BackendConfig | None = None,
    *,
    db: Database | None = None,
    event_manager: EventManager | None = None,
) -> Starlette:
    """Create a configured Starlette ASGI application."""
    cfg = config or BackendConfig.from_env()
    service = BackendService(cfg, db=db, event_manager=event_manager)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        if cfg.auto_load_model and not service.event_manager.detector.is_loaded:
            await anyio.to_thread.run_sync(service.event_manager.detector.load)
        yield

    routes = [
        Route("/", root, methods=["GET"]),
        Route("/docs", docs_page, methods=["GET"]),
        Route("/openapi.json", openapi_json, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/status", status, methods=["GET"]),
        Route("/api/detect", detect, methods=["POST"]),
        Route("/api/detect/annotated", detect_annotated, methods=["POST"]),
        Route("/api/events", list_events, methods=["GET"]),
        Route("/api/events", clear_events, methods=["DELETE"]),
        Route("/api/events/{event_id:int}", get_event, methods=["GET"]),
        Route("/api/events/{event_id:int}", delete_event, methods=["DELETE"]),
        Route("/api/events/{event_id:int}/image", get_event_image, methods=["GET"]),
        Route("/api/stats", stats, methods=["GET"]),
        Route("/api/settings", get_settings, methods=["GET"]),
        Route("/api/settings", patch_settings, methods=["PATCH"]),
        Route("/api/categories", get_categories, methods=["GET"]),
        Route("/api/categories/animals", add_animal_category, methods=["POST"]),
        Route("/api/model/status", model_status, methods=["GET"]),
        Route("/api/model/load", model_load, methods=["POST"]),
        Route("/api/alerts/sounds", list_alert_sounds, methods=["GET"]),
        Route("/api/alerts/sounds/{name:str}", get_alert_sound, methods=["GET"]),
        Route("/api/devices", list_devices, methods=["GET"]),
        Route("/api/device/heartbeat", device_heartbeat, methods=["POST"]),
        Route("/api/device/motion", device_motion, methods=["POST"]),
        Route("/api/device/upload", device_upload, methods=["POST"]),
        WebSocketRoute("/ws/events", ws_events),
    ]

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]

    async def handle_db_error(_request: Request, exc: DatabaseError) -> Response:
        return JSONResponse({"error": str(exc)}, status_code=500)

    app = Starlette(
        routes=routes,
        middleware=middleware,
        lifespan=lifespan,
        exception_handlers={DatabaseError: handle_db_error},
    )
    app.state.service = service
    return app


app = create_app()
