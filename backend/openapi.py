"""OpenAPI 3.1 specification and offline-friendly HTML docs page."""
from __future__ import annotations

from typing import Any


def build_openapi_spec(version: str = "1.0.0") -> dict[str, Any]:
    """Return an OpenAPI 3.1 schema covering all SFIDS backend endpoints."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "SFIDS Backend API",
            "version": version,
            "description": (
                "Free, self-hosted, offline-first backend service for the "
                "Smart Farm Intrusion Detection System (SFIDS). Accepts images "
                "from web apps, mobile apps, or ESP32-CAM devices, runs local "
                "YOLOv8n detection, persists events in SQLite, and pushes live "
                "alerts over WebSocket (/ws/events)."
            ),
        },
        "servers": [{"url": "/"}],
        "components": {
            "securitySchemes": {
                "ApiKeyHeader": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-API-Key",
                    "description": "Only required when SFIDS_API_KEY env var is set.",
                },
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                },
            }
        },
        "paths": {
            "/api/health": {
                "get": {
                    "summary": "Health check",
                    "tags": ["System"],
                    "responses": {"200": {"description": "Service liveness & status"}},
                }
            },
            "/api/status": {
                "get": {
                    "summary": "Full system status",
                    "tags": ["System"],
                    "responses": {"200": {"description": "Pipeline, model, DB, devices & WS count"}},
                }
            },
            "/api/detect": {
                "post": {
                    "summary": "Detect humans/animals in an uploaded image",
                    "tags": ["Detection"],
                    "parameters": [
                        {"name": "source", "in": "query", "schema": {"type": "string", "default": "API Upload"}},
                        {"name": "force_save", "in": "query", "schema": {"type": "boolean", "default": True}},
                        {"name": "include_image", "in": "query", "schema": {"type": "boolean", "default": False}},
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "file": {"type": "string", "format": "binary"},
                                    },
                                }
                            },
                            "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                            "image/png": {"schema": {"type": "string", "format": "binary"}},
                        },
                    },
                    "responses": {
                        "200": {"description": "Detection result JSON"},
                        "400": {"description": "Invalid image or request"},
                    },
                }
            },
            "/api/detect/annotated": {
                "post": {
                    "summary": "Detect objects and return annotated JPEG bytes",
                    "tags": ["Detection"],
                    "responses": {
                        "200": {"description": "Annotated JPEG image with bounding boxes"},
                    },
                }
            },
            "/api/events": {
                "get": {
                    "summary": "List detection events",
                    "tags": ["Events"],
                    "parameters": [
                        {"name": "category", "in": "query", "schema": {"type": "string", "enum": ["all", "human", "animal", "other", "intrusion"], "default": "all"}},
                        {"name": "date_from", "in": "query", "schema": {"type": "string", "example": "2026-12-01"}},
                        {"name": "date_to", "in": "query", "schema": {"type": "string", "example": "2026-12-31"}},
                        {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 50}},
                        {"name": "offset", "in": "query", "schema": {"type": "integer", "default": 0}},
                    ],
                    "responses": {"200": {"description": "Paginated list of events"}},
                },
                "delete": {
                    "summary": "Clear all detection events (requires ?confirm=true)",
                    "tags": ["Events"],
                    "parameters": [
                        {"name": "confirm", "in": "query", "required": True, "schema": {"type": "boolean"}},
                    ],
                    "responses": {"200": {"description": "Deleted count"}},
                },
            },
            "/api/events/{event_id}": {
                "get": {
                    "summary": "Get one detection event by ID",
                    "tags": ["Events"],
                    "parameters": [{"name": "event_id", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"description": "Event record"}, "404": {"description": "Not found"}},
                },
                "delete": {
                    "summary": "Delete a detection event by ID",
                    "tags": ["Events"],
                    "parameters": [
                        {"name": "event_id", "in": "path", "required": True, "schema": {"type": "integer"}},
                        {"name": "delete_file", "in": "query", "schema": {"type": "boolean", "default": False}},
                    ],
                    "responses": {"200": {"description": "Deleted"}, "404": {"description": "Not found"}},
                },
            },
            "/api/events/{event_id}/image": {
                "get": {
                    "summary": "Download the saved capture image for an event",
                    "tags": ["Events"],
                    "parameters": [{"name": "event_id", "in": "path", "required": True, "schema": {"type": "integer"}}],
                    "responses": {"200": {"description": "JPEG image"}, "404": {"description": "Image not found"}},
                }
            },
            "/api/stats": {
                "get": {
                    "summary": "Aggregate farm intrusion statistics",
                    "tags": ["Events"],
                    "responses": {"200": {"description": "Totals, breakdown by type, today's counts"}},
                }
            },
            "/api/settings": {
                "get": {
                    "summary": "Get all persistent settings and schema",
                    "tags": ["Settings"],
                    "responses": {"200": {"description": "Settings dict + schema"}},
                },
                "patch": {
                    "summary": "Update one or more settings",
                    "tags": ["Settings"],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"type": "object"}}},
                    },
                    "responses": {"200": {"description": "Updated settings"}},
                },
            },
            "/api/categories": {
                "get": {
                    "summary": "Supported HUMAN and ANIMAL class labels",
                    "tags": ["Detection"],
                    "responses": {"200": {"description": "Category label sets"}},
                }
            },
            "/api/categories/animals": {
                "post": {
                    "summary": "Register a custom animal class label at runtime",
                    "tags": ["Detection"],
                    "responses": {"200": {"description": "Updated categories"}},
                }
            },
            "/api/model/status": {
                "get": {
                    "summary": "Get YOLO model status",
                    "tags": ["Model"],
                    "responses": {"200": {"description": "Model status"}},
                }
            },
            "/api/model/load": {
                "post": {
                    "summary": "Load (or download if download=true) the local YOLO model",
                    "tags": ["Model"],
                    "responses": {"200": {"description": "Model load status"}},
                }
            },
            "/api/alerts/sounds": {
                "get": {
                    "summary": "List built-in offline alert sounds",
                    "tags": ["Alerts"],
                    "responses": {"200": {"description": "Sound catalog"}},
                }
            },
            "/api/alerts/sounds/{name}": {
                "get": {
                    "summary": "Stream WAV file for a built-in alert sound",
                    "tags": ["Alerts"],
                    "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "WAV audio"}},
                }
            },
            "/api/devices": {
                "get": {
                    "summary": "List registered ESP32-CAM / IoT devices",
                    "tags": ["Devices (ESP32)"],
                    "responses": {"200": {"description": "Devices list with online flag"}},
                }
            },
            "/api/device/heartbeat": {
                "post": {
                    "summary": "ESP32-CAM heartbeat / check-in",
                    "tags": ["Devices (ESP32)"],
                    "responses": {"200": {"description": "Updated device record"}},
                }
            },
            "/api/device/motion": {
                "post": {
                    "summary": "ESP32-CAM PIR motion trigger event",
                    "tags": ["Devices (ESP32)"],
                    "responses": {"200": {"description": "Motion recorded & broadcast to WS clients"}},
                }
            },
            "/api/device/upload": {
                "post": {
                    "summary": "ESP32-CAM image upload (multipart or raw JPEG body)",
                    "tags": ["Devices (ESP32)"],
                    "parameters": [{"name": "device_id", "in": "query", "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "Detection result JSON"}},
                }
            },
        },
    }


def render_docs_html(version: str = "1.0.0") -> str:
    """Self-contained offline API docs & quick tester (zero CDN dependencies)."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SFIDS Backend API Docs</title>
<style>
  :root {{
    --bg: #f4f8f4;
    --card: #ffffff;
    --ink: #1e3126;
    --muted: #526a5b;
    --border: #d5e5d8;
    --green: #2c7a45;
    --green-soft: #e6f4ea;
    --blue: #23648e;
    --blue-soft: #e5f1f8;
    --amber: #8a6100;
    --amber-soft: #fff5d6;
    --red: #a32d48;
    --red-soft: #fdecef;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.45;
  }}
  header {{
    background: var(--card); border-bottom: 1px solid var(--border);
    padding: 20px 28px; display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 1.35rem; }}
  header p {{ margin: 4px 0 0; color: var(--muted); font-size: 0.92rem; }}
  .pill {{
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; background: var(--green-soft); color: var(--green);
  }}
  main {{ max-width: 1020px; margin: 24px auto; padding: 0 20px 48px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 18px;
  }}
  .card h2 {{ margin: 0 0 12px; font-size: 1.08rem; }}
  .row {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #edf3ee; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.86em;
    background: #eef4ef; padding: 2px 6px; border-radius: 5px;
  }}
  .m {{
    display: inline-block; min-width: 62px; text-align: center; padding: 2px 8px;
    border-radius: 6px; font-size: 0.75rem; font-weight: 700;
  }}
  .GET {{ background: var(--blue-soft); color: var(--blue); }}
  .POST {{ background: var(--green-soft); color: var(--green); }}
  .PATCH {{ background: var(--amber-soft); color: var(--amber); }}
  .DELETE {{ background: var(--red-soft); color: var(--red); }}
  .WS {{ background: #eee8fb; color: #533099; }}
  button {{
    background: var(--green); color: #fff; border: none; border-radius: 8px;
    padding: 8px 14px; font-weight: 600; cursor: pointer;
  }}
  button.secondary {{ background: #e8f0ea; color: var(--ink); }}
  input[type="text"], input[type="file"] {{
    padding: 7px 10px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 0.9rem; background: #fff;
  }}
  pre {{
    background: #17231c; color: #dcefe1; padding: 14px; border-radius: 10px;
    overflow: auto; max-height: 360px; font-size: 0.82rem; margin: 10px 0 0;
  }}
  a {{ color: var(--green); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>SFIDS Backend API</h1>
    <p>Free, offline-first REST &amp; WebSocket service for Smart Farm Intrusion Detection</p>
  </div>
  <div>
    <span class="pill">v{version}</span>
    <span class="pill" style="background:var(--blue-soft);color:var(--blue);">OpenAPI 3.1</span>
    <a href="/openapi.json" style="margin-left:10px;font-size:0.88rem;font-weight:600;">/openapi.json</a>
  </div>
</header>
<main>
  <div class="card">
    <h2>Quick Tester (Offline)</h2>
    <div class="row">
      <input type="text" id="apiKey" placeholder="Optional X-API-Key (if enabled)" style="min-width:240px" />
      <button class="secondary" onclick="callJson('/api/health')">GET /api/health</button>
      <button class="secondary" onclick="callJson('/api/status')">GET /api/status</button>
      <button class="secondary" onclick="callJson('/api/stats')">GET /api/stats</button>
      <button class="secondary" onclick="callJson('/api/events?limit=10')">GET /api/events</button>
      <button class="secondary" onclick="callJson('/api/devices')">GET /api/devices</button>
    </div>
    <div class="row">
      <input type="file" id="imgFile" accept="image/*" />
      <button onclick="uploadDetect()">POST /api/detect</button>
    </div>
    <pre id="output">Click a button above or upload an image to test the backend.</pre>
  </div>

  <div class="card">
    <h2>Endpoints</h2>
    <table>
      <thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead>
      <tbody>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/health</code></td><td>Lightweight liveness check (no auth required)</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/status</code></td><td>Pipeline, YOLO model, stats, devices &amp; WS client count</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/detect</code></td><td>Upload image (multipart or raw JPEG/PNG) &rarr; YOLO &rarr; DB &rarr; WS alert</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/detect/annotated</code></td><td>Same pipeline, returns annotated JPEG image bytes directly</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/events</code></td><td>List events (<code>category</code>, <code>date_from</code>, <code>date_to</code>, <code>limit</code>, <code>offset</code>)</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/events/{{event_id}}</code></td><td>Get single event record</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/events/{{event_id}}/image</code></td><td>Download saved image for an event</td></tr>
        <tr><td><span class="m DELETE">DELETE</span></td><td><code>/api/events/{{event_id}}</code></td><td>Delete one event (<code>?delete_file=true</code> to also remove image)</td></tr>
        <tr><td><span class="m DELETE">DELETE</span></td><td><code>/api/events</code></td><td>Clear all events (requires <code>?confirm=true</code>)</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/stats</code></td><td>Aggregate totals, breakdown by event type, and today's stats</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/settings</code></td><td>Read persistent SQLite settings and schema</td></tr>
        <tr><td><span class="m PATCH">PATCH</span></td><td><code>/api/settings</code></td><td>Validate and update settings in SQLite</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/categories</code></td><td>Supported HUMAN and ANIMAL class labels</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/categories/animals</code></td><td>Register a custom animal class label at runtime</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/model/status</code></td><td>Local YOLO model status</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/model/load</code></td><td>Load model (optional <code>{{"download": true}}</code>)</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/alerts/sounds</code></td><td>Built-in offline alert sound catalog</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/alerts/sounds/{{name}}</code></td><td>Stream built-in WAV alert file</td></tr>
        <tr><td><span class="m GET">GET</span></td><td><code>/api/devices</code></td><td>List registered ESP32-CAM / IoT devices &amp; online state</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/device/heartbeat</code></td><td>ESP32-CAM check-in (<code>device_id</code>, <code>rssi</code>, <code>firmware</code>, <code>ip</code>)</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/device/motion</code></td><td>ESP32-CAM PIR motion trigger &rarr; broadcasts to WS clients</td></tr>
        <tr><td><span class="m POST">POST</span></td><td><code>/api/device/upload</code></td><td>ESP32-CAM JPEG upload (multipart or raw JPEG body)</td></tr>
        <tr><td><span class="m WS">WS</span></td><td><code>/ws/events</code></td><td>Real-time JSON push stream for detections, alerts &amp; PIR motion</td></tr>
      </tbody>
    </table>
  </div>
</main>
<script>
function authHeaders() {{
  const key = document.getElementById('apiKey').value.trim();
  return key ? {{ 'X-API-Key': key }} : {{}};
}}
function show(data) {{
  document.getElementById('output').textContent =
    typeof data === 'string' ? data : JSON.stringify(data, null, 2);
}}
async function callJson(url) {{
  try {{
    const res = await fetch(url, {{ headers: authHeaders() }});
    const text = await res.text();
    try {{ show({{ status: res.status, body: JSON.parse(text) }}); }}
    catch {{ show({{ status: res.status, body: text }}); }}
  }} catch (err) {{
    show('Request error: ' + err);
  }}
}}
async function uploadDetect() {{
  const input = document.getElementById('imgFile');
  if (!input.files.length) {{ show('Choose an image file first.'); return; }}
  const fd = new FormData();
  fd.append('file', input.files[0]);
  show('Running detection...');
  try {{
    const res = await fetch('/api/detect', {{
      method: 'POST', headers: authHeaders(), body: fd
    }});
    show({{ status: res.status, body: await res.json() }});
  }} catch (err) {{
    show('Upload error: ' + err);
  }}
}}
</script>
</body>
</html>
"""
