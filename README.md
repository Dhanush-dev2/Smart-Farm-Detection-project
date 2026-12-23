# 🌾 Smart Farm Intrusion Detection System (SFIDS)

An **offline-first**, AI-powered farm monitoring application. It detects humans and animals entering agricultural fields using motion triggers, image capture, computer vision (OpenCV) and a local YOLO model, stores every event in SQLite, and shows local alerts.

No physical hardware is required in this version. It runs with a **laptop webcam** and a **simulated PIR sensor**. The architecture is ready for a future ESP32-CAM (OV2640), real HC-SR501 PIR sensor, MicroSD storage and night vision.

> **SIMULATION MODE:** the PIR sensor is simulated in software. The application never pretends that physical hardware is connected. The ESP32 module is a clear placeholder only.

---

## 1. Introduction

SFIDS monitors a farm field and answers one question: *did a human or an animal enter the monitored area?*

Main features:

- Simulated PIR motion sensor (start, stop, motion, no motion, status).
- Laptop webcam live feed, manual capture and automatic capture on motion.
- Local YOLO object detection (Ultralytics YOLOv8n, 80 COCO classes) with bounding boxes and confidence scores.
- Human / Animal / Other classification. Multiple objects and mixed events are counted separately.
- Decision engine with configurable cooldown to stop duplicate events from every frame.
- SQLite storage for detection events and persistent settings.
- Detection history with category and date filters, image inspection and record delete.
- Local alerts (on-screen alert + optional local WAV sound). No cloud notifications.
- Dark Monokai-inspired dashboard with six sections: Dashboard, Live Monitoring, AI Detection, Detection History, Hardware Simulation, Settings.

**Model limitation:** the pretrained YOLOv8n model knows 80 COCO classes. It **cannot identify every animal species** (for example wild boar or monkey). New animal labels can be added later with a custom-trained model and `register_animal_class()` in `detection/classification.py`.

---

## 2. Architecture Overview

```text
FARM FIELD (simulated)
   │
   ▼
PIR SENSOR  (hardware/simulated_pir.py  ── or future ── hardware/esp32_controller.py)
   │  motion event
   ▼
CAMERA      (hardware/simulated_camera.py, laptop webcam via OpenCV)
   │  captured image → captured_images/
   ▼
EVENT MANAGER (core/event_manager.py)
   │
   ├──► OBJECT DETECTOR (detection/object_detection.py, local YOLOv8n)
   │        └── CLASSIFICATION (detection/classification.py: HUMAN / ANIMAL / OTHER)
   │
   ├──► DECISION ENGINE (core/decision_engine.py: intrusion type + cooldown)
   │
   ├──► IMAGE PROCESSING (detection/image_processing.py: boxes, labels, saving)
   │
   ├──► DATABASE (database/db.py, SQLite: detection_events + system_settings)
   │
   └──► LOCAL ALERTS (alerts/local_alert.py: on-screen alert + optional sound)
             │
             ▼
        STREAMLIT DASHBOARD (app.py)
```

| Layer | Files | Responsibility |
|---|---|---|
| Hardware abstraction | `hardware/base_sensor.py`, `hardware/base_camera.py` | Common interfaces for simulated and real hardware |
| Simulated hardware | `hardware/simulated_pir.py`, `hardware/simulated_camera.py` | Software PIR sensor, laptop webcam capture and save |
| Future hardware | `hardware/esp32_controller.py` | Placeholder ESP32-CAM / PIR interface |
| Detection | `detection/object_detection.py`, `detection/classification.py`, `detection/image_processing.py` | YOLO inference, label categories, OpenCV helpers, optional webcam motion detector |
| Core | `core/decision_engine.py`, `core/event_manager.py` | Intrusion rules, cooldown, full processing pipeline |
| Persistence | `database/db.py` | SQLite events, filters, statistics, settings |
| Alerts | `alerts/local_alert.py` | Local alert data and optional WAV playback |
| Simulation control | `simulation/simulation_manager.py` | Joins PIR, camera and pipeline |
| Configuration | `utils/config.py` | Relative project paths, defaults, alert sound generation |
| User interface | `app.py` | Streamlit dashboard (all six pages) |

Because the dashboard and detection code only use `BaseSensor`, `BaseCamera` and `EventManager`, real ESP32 hardware can replace the simulated hardware **without rewriting the AI detection or dashboard modules**.

---

## 3. Prerequisites

- Windows 10 or Windows 11 (developed and tested there).
- Python 3.11 or newer (tested with Python 3.13).
- A laptop webcam for live capture (optional for upload testing).
- About 2 GB free disk space (PyTorch, Ultralytics and the model).
- Internet access **only once** during setup, to install packages and download the model.
- No Arduino, ESP32, PIR sensor or other hardware is required.

---

## 4. Installation (Windows, PowerShell or Command Prompt)

Open a terminal in the project folder (`Smart Farm Detection project12`).

### 4.1 Create a virtual environment

```bat
python -m venv venv
```

### 4.2 Activate the virtual environment

```bat
venv\Scripts\activate
```

### 4.3 Install dependencies

```bat
pip install -r requirements.txt
```

> Use the virtual environment. Installing PyTorch into the Windows user site-packages can fail on long file paths.

### 4.4 Set up the AI model (once, while online)

```bat
python setup_model.py
```

This downloads `yolov8n.pt` (about 6.5 MB) into `models/` and checks that it loads with 80 COCO classes. You can also download it from the **Settings → Download / Load Model** button in the app.

Sample test images are in `sample_images/`:

| File | Expected result |
|---|---|
| `sample_images/zidane.jpg` | Human intrusion (2 persons) |
| `sample_images/bus.jpg` | Human intrusion (3 persons) + 1 other object (bus) |
| `sample_images/cow_test.jpg` | Animal intrusion (1 cow) |

### 4.5 Run the application

```bat
streamlit run app.py
```

The dashboard opens at `http://localhost:8501` in your browser.

---

## 5. How to Use Simulation Mode

1. Open **Live Monitoring** (or **Hardware Simulation**).
2. Click **Start Monitoring**. The app opens the laptop webcam (device index from Settings, default `0`) and arms the simulated PIR sensor.
3. Click **Simulate PIR Motion**. This acts like a PIR trigger: one webcam frame is captured, saved to `captured_images/`, and passed through YOLO → decision engine → database → alert.
4. The live view shows the annotate result, bounding boxes, category counts, confidence scores and a local alert if a human or animal is found.
5. **Simulate No Motion** clears the simulated motion state. **Capture Now** captures a frame without a PIR trigger. **Stop Monitoring** stops the PIR and releases the camera.
6. On **Live Monitoring** you can also enable *Auto-detect webcam motion with OpenCV background subtraction* to trigger captures from real webcam movement (still subject to the cooldown).

If the webcam is missing or already in use, the app shows a clear error and keeps running. Upload testing still works without a camera.

**Hardware Simulation page** shows the simulated PIR status, camera status, manual connect/disconnect, motion events and the future ESP32 placeholder. A yellow **SIMULATION MODE** banner is always visible.

---

## 6. How to Test Image Detection

1. Open **AI Detection**.
2. Upload any JPG, PNG, BMP or WebP image (for example `sample_images/cow_test.jpg`).
3. Click **Analyze Image**.
4. The result shows:
   - annotated image with bounding boxes and confidence percentages,
   - each detected object with category (`HUMAN`, `ANIMAL`, `OTHER`),
   - event classification (`HUMAN INTRUSION`, `ANIMAL INTRUSION`, `HUMAN AND ANIMAL INTRUSION`, or `NO RELEVANT INTRUSION`),
   - the stored event ID and saved image path.
5. Open **Detection History** or **Dashboard** to see the stored event.

Notes:

- Analysed uploads are saved as `Manual Upload` events in the database.
- If an event is inside the cooldown period, the detection is shown but the duplicate event is not recorded again.
- The confidence threshold (default `0.45`) and cooldown (default `10` seconds) are changed on the **Settings** page.

---

## 7. Offline Operation

Normal operation does **not** need internet:

- Camera access uses local OpenCV only.
- Inference uses the local file `models/yolov8n.pt`.
- Events and settings are stored in `database/sfids.db`.
- Images are stored in `captured_images/`.
- Alerts are local (screen alert and `assets/sounds/alert.wav`).
- Streamlit telemetry is disabled in `.streamlit/config.toml`.

Internet is needed only for: `pip install -r requirements.txt` and the one-time `python setup_model.py` download. After that, disconnect the network, start the app, analyze an image and check that detection and saving still work.

The optional **Download / Load Model** button in Settings is the only feature that may use the network (when the model file is missing).

---

## 8. Settings

Stored persistently in the SQLite table `system_settings`:

| Setting | Default | Description |
|---|---|---|
| AI Confidence Threshold | 0.45 | Minimum confidence for a detection to count |
| Motion Detection Cooldown | 10 s | Minimum time between two recorded events |
| Camera Device Index | 0 | OpenCV webcam index |
| Image Storage Directory | `captured_images` | Folder for saved images (relative to project root) |
| Automatic Image Capture | true | Save an image automatically on simulated motion |
| Simulation Mode | true | Marks the interface as simulation mode (ESP32 is placeholder only) |
| Alert Sound | true | Play local WAV sound on intrusion |

Settings also include model management, sound test, database info and clearing detection history.

---

## 9. Database Schema (SQLite)

**`detection_events`**

| Field | Description |
|---|---|
| `event_id` | Auto-increment primary key |
| `timestamp` | `YYYY-MM-DD HH:MM:SS` |
| `event_type` | `HUMAN_INTRUSION`, `ANIMAL_INTRUSION`, `MIXED_INTRUSION`, `NO_RELEVANT_INTRUSION` |
| `object_class` | Detected labels with counts, for example `person x1, cow x2` |
| `confidence` | Highest confidence score (0–1) |
| `object_count` | Total detected objects |
| `image_path` | Project-relative image path (or empty) |
| `source` | For example `Simulated PIR + Webcam`, `Manual Capture`, `Manual Upload` |
| `detection_status` | Display text, for example `HUMAN INTRUSION` |
| `human_count`, `animal_count`, `other_count` | Counts per category (used by statistics and filters) |

**`system_settings`**: `setting_id`, `setting_name`, `setting_value`.

The database is created automatically at `database/sfids.db`. No manual setup is needed.

---

## 10. Decision Rules

| Situation | Event type | Recorded | Alert |
|---|---|---|---|
| Person detected | `HUMAN_INTRUSION` | Yes | High (screen + optional sound) |
| Animal detected | `ANIMAL_INTRUSION` | Yes | Medium (screen + optional sound) |
| Person and animal detected | `MIXED_INTRUSION` | Yes | High |
| Only other objects (car, bus, …) | `NO_RELEVANT_INTRUSION` | Yes | None |
| Nothing detected | - | No | None |
| Any event inside the cooldown period | suppressed | No | None |

Multiple animals are counted separately (for example `cow x2, dog x1` = 3 animals).

---

## 11. Tests

Run the automated tests from the project root:

```bat
pytest tests -q
```

Covered: simulated PIR activation, camera capture (mocked webcam), image saving, image loading/errors, human/animal/other classification, decision engine rules, cooldown/duplicate prevention, SQLite insert/filter/stats/delete/settings, event pipeline with a stub detector, missing image handling, inference failure handling, and a real local YOLO inference smoke test (skipped only if the model is not downloaded).

---

## 12. Future ESP32 Integration

`hardware/esp32_controller.py` holds the placeholder interfaces:

- `ESP32MotionSensor` (extends `BaseSensor`) — planned: receive motion events from the board.
- `ESP32Camera` (extends `BaseCamera`) — planned: fetch JPEG frames from `GET http://<esp32-ip>/capture`.
- `ESP32Controller` — combined placeholder with `status()`.

All methods raise `ESP32ControllerError` with a "not implemented yet" message. Nothing in the current app calls them.

To integrate real hardware later:

1. Program the ESP32-CAM (OV2640) with a PIR sensor on a GPIO pin. On motion, capture a JPEG and expose it on the local network (for example `/motion`, `/capture`, `/status`).
2. Optionally mirror images to the MicroSD card.
3. Implement the placeholder methods with HTTP calls over the local Wi-Fi network (no internet needed).
4. Switch the manager in `simulation/simulation_manager.py` to use `ESP32MotionSensor` / `ESP32Camera` instead of the simulated classes.
5. Keep `config` flag `simulation_mode=false` to show hardware mode.

The AI detection, decision engine, database, alerts and dashboard need no changes.

---

## 13. Project Structure

```text
Smart-Farm-Detection/            (this project folder)
├── app.py                       Streamlit dashboard (6 pages)
├── setup_model.py               One-time offline model download
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml              Dark theme, telemetry off, upload limit
├── hardware/
│   ├── __init__.py
│   ├── base_sensor.py
│   ├── base_camera.py
│   ├── simulated_pir.py
│   ├── simulated_camera.py
│   └── esp32_controller.py
├── detection/
│   ├── __init__.py
│   ├── image_processing.py
│   ├── object_detection.py
│   └── classification.py
├── core/
│   ├── __init__.py
│   ├── decision_engine.py
│   └── event_manager.py
├── database/
│   ├── __init__.py
│   └── db.py
├── alerts/
│   ├── __init__.py
│   └── local_alert.py
├── simulation/
│   ├── __init__.py
│   └── simulation_manager.py
├── utils/
│   ├── __init__.py
│   └── config.py
├── captured_images/             Saved captures (created automatically)
├── models/                      yolov8n.pt (downloaded once)
├── assets/sounds/               alert.wav (generated automatically)
├── sample_images/               Test images
└── tests/
    ├── conftest.py
    ├── test_camera.py (tests/test_simulation.py)
    ├── test_detection.py
    ├── test_decision_engine.py
    ├── test_database.py
    └── test_event_manager cases (inside test_detection.py)
```

---

## 14. Troubleshooting

| Problem | Solution |
|---|---|
| Camera will not open | Close other apps using the webcam, or change **Camera Device Index** in Settings. Upload testing still works. |
| "AI model file is missing" | Run `python setup_model.py` once while online, or use **Settings → Download / Load Model**. |
| Model download fails | Check the internet connection and run `python setup_model.py` again. |
| `No module named streamlit` | Activate the virtual environment first: `venv\Scripts\activate`. |
| No alert sound | Windows only; check the **Alert Sound** setting and test it in Settings. On-screen alerts still work. |
| Import or package errors | Reinstall: `pip install -r requirements.txt`. |

No cloud APIs, paid services or internet connections are used during normal operation.
