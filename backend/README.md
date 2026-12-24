# SFIDS Backend Service (100% Free)

A **free, open-source, offline-first** REST & WebSocket backend service for the
**Smart Farm Intrusion Detection System (SFIDS)**.

- **Zero new dependencies**: built on **Starlette + Uvicorn + WebSockets**, which are already installed in the project's `venv`.
- **Shares the same SQLite database (`database/sfids.db`)** and YOLOv8n pipeline as the Streamlit dashboard (`app.py`).
- **Ready for ESP32-CAM + PIR hardware**: devices can send heartbeats, PIR motion triggers, and raw JPEG or multipart image uploads.
- **Real-time push alerts**: clients can subscribe to `ws://<host>:8000/ws/events`.
- **Self-contained offline API docs**: open `http://localhost:8000/docs` (no CDN or internet required).

---

## 1. Run Locally for Free (Recommended)

From the project root:

```powershell
.\venv\Scripts\activate
python run_backend.py
```

Endpoints available immediately:

| URL | Description |
|-----|-------------|
| `http://localhost:8000/docs` | Interactive offline API docs & image tester |
| `http://localhost:8000/openapi.json` | OpenAPI 3.1 schema (Postman / Insomnia / Swagger) |
| `http://localhost:8000/api/health` | Health check |
| `http://localhost:8000/api/status` | System, model, DB, devices & WebSocket status |
| `ws://localhost:8000/ws/events` | Real-time JSON stream of detections & PIR motion |

---

## 2. Environment Variables (All Optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `SFIDS_HOST` | `0.0.0.0` | Bind host |
| `SFIDS_PORT` (or `PORT`) | `8000` | Listen port |
| `SFIDS_API_KEY` | *(empty — auth off)* | Set a secret key to protect API & WS endpoints via `X-API-Key`, `Authorization: Bearer <key>`, or `?api_key=<key>` |
| `SFIDS_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `SFIDS_DB_PATH` | `database/sfids.db` | Custom SQLite database path |
| `SFIDS_MAX_UPLOAD_MB` | `10` | Max upload image size in MB |
| `SFIDS_AUTO_LOAD_MODEL` | `true` | Load YOLOv8n automatically on startup (`false` saves RAM on tiny free hosts until first request) |
| `SFIDS_TRIGGER_LOCAL_SOUND` | `false` | Play Windows alert WAV on the server PC when an intrusion is detected |
| `SFIDS_DEVICE_TIMEOUT_S` | `120` | Seconds before an IoT device is marked `online: false` |

Example with API key enabled:

```powershell
$env:SFIDS_API_KEY = "my-secret-farm-key"
python run_backend.py
```

---

## 3. Main API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/api/health` | Liveness check (always unauthenticated) |
| `GET` | `/api/status` | Pipeline, model, stats, devices & WS client count |
| `POST` | `/api/detect` | Upload image (`multipart/form-data` field `file` or raw `image/jpeg`) → YOLO → SQLite → WS alert |
| `POST` | `/api/detect/annotated` | Same pipeline, returns annotated JPEG image bytes directly |
| `GET` | `/api/events` | List events (`category`, `date_from`, `date_to`, `limit`, `offset`) |
| `GET` | `/api/events/{event_id}` | Get one event |
| `GET` | `/api/events/{event_id}/image` | Download saved event image |
| `DELETE` | `/api/events/{event_id}` | Delete an event (`?delete_file=true` to also delete image) |
| `DELETE` | `/api/events?confirm=true` | Clear all events |
| `GET` | `/api/stats` | Totals, breakdown by `event_type`, and today's stats |
| `GET` | `/api/settings` | Get all settings and schema |
| `PATCH` | `/api/settings` | Validate & update settings in SQLite |
| `GET` | `/api/categories` | Supported `HUMAN` & `ANIMAL` labels |
| `POST` | `/api/categories/animals` | Register a custom animal label (`{"label": "wild boar"}`) |
| `GET` | `/api/model/status` | Model load state |
| `POST` | `/api/model/load` | Load model (pass `{"download": true}` to download if missing) |
| `GET` | `/api/alerts/sounds` | Built-in offline alert sound catalog |
| `GET` | `/api/alerts/sounds/{name}` | Stream alert WAV file (`chime`, `alert`, `bird`, `bell`) |
| `GET` | `/api/devices` | List registered ESP32-CAM / IoT devices |
| `POST` | `/api/device/heartbeat` | Device check-in (`device_id`, `ip`, `firmware`, `rssi`) |
| `POST` | `/api/device/motion` | PIR motion trigger (persists timestamp & pushes WS alert) |
| `POST` | `/api/device/upload` | ESP32-CAM image upload (`?device_id=cam-north`, multipart or raw JPEG) |

### Quick `curl` test

```powershell
curl.exe -X POST "http://localhost:8000/api/detect" -F "file=@sample_images/cow_test.jpg"
```

---

## 4. Free Hosting Options ($0/month)

| Option | Free Specs | Best For | Setup |
|--------|-----------|----------|-------|
| **Your PC + Cloudflare Tunnel** *(Best for home farms)* | Unlimited RAM/CPU, permanent SQLite & images | Local farm Wi-Fi + remote access | Run `.\start_backend_and_tunnel.ps1` (installs/uses free `cloudflared` with auto-generated API key & zero port forwarding) |
| **Hugging Face Spaces (Docker)** | **2 vCPU / 16 GB RAM free** | Always-accessible cloud YOLO demo | Create a Docker Space, upload repo, copy `backend/Dockerfile` as root `Dockerfile` (uses port `7860` by default) |
| **Oracle Cloud Always Free VM** | Up to 4 ARM cores / 24 GB RAM | 24/7 free production server with persistent disk | Install Docker or Python venv, run `uvicorn backend.server:app --host 0.0.0.0 --port 8000` |
| **Render Free Web Service** | 512 MB RAM (sleeps when idle) | Quick blueprint deploy | Connect repo and apply `backend/render.yaml` (note: keep `SFIDS_AUTO_LOAD_MODEL=false` because PyTorch + YOLO is tight in 512 MB) |

> **Tip on free cloud hosts:** Free container tiers (Hugging Face Spaces, Render) have ephemeral filesystems. Back up `database/sfids.db` periodically or run on your own PC / Oracle Always Free VM for permanent storage. Always set `SFIDS_API_KEY` before exposing your backend to the internet.

---

## 5. ESP32-CAM Upload Example (Arduino)

Send a captured JPEG directly to `/api/device/upload`:

```cpp
HTTPClient http;
http.begin("http://<SERVER_IP>:8000/api/device/upload?device_id=farm-cam-1");
http.addHeader("Content-Type", "image/jpeg");
// Uncomment if SFIDS_API_KEY is set:
// http.addHeader("X-API-Key", "my-secret-farm-key");
int httpCode = http.POST(fb->buf, fb->len);
String response = http.getString();
http.end();
```
