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
- Intelligent local alert sounds: play only for living beings (HUMAN, ANIMAL, MIXED). Vehicles and other objects never play a sound. No cloud notifications.
- 4 built-in pleasant alert sounds (Gentle Chime, Classic Beep, Bird Chirp, Farm Bell), volume control and a mute option. The chosen sound is stored in SQLite.
- Light, child-friendly farm dashboard with soft green, light blue, white and gentle yellow accents, rounded cards and simple labels.
- Seven sections: Dashboard, Live Monitoring, AI Detection, Detection History, Hardware Simulation, Hardware Setup Guide, Settings.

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
| Alerts | `alerts/local_alert.py` | Alert data for living beings and local WAV playback with chosen sound, volume and mute |
| Simulation control | `simulation/simulation_manager.py` | Joins PIR, camera and pipeline |
| Configuration | `utils/config.py` | Relative project paths, defaults, built-in alert sound catalog and local WAV generation |
| User interface | `app.py` | Streamlit dashboard (all seven pages) |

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
- Alerts are local (screen alert and built-in WAV files in `assets/sounds/`).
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
| Alert Sound | true | Play the selected local sound on a human or animal intrusion |
| Alert Sound Style | `chime` | Selected built-in sound: `chime`, `alert`, `bird` or `bell` |
| Alert Volume | 70 | Sound volume from 0 (silent) to 100 (full) |
| Mute Alert Sounds | false | Stop all alert sounds; on-screen alerts still show |

The **Alert Sound Settings** section on the Settings page lets you select one of the built-in sounds, play a preview for each sound, set the volume and mute alerts. The selected sound is used by the intelligent alert system. Alert sounds play only for human and animal events (including mixed events). They never play for vehicles or other non-living objects, when nothing relevant is detected, or when an event is suppressed by the cooldown.

Settings also include model management, database info and clearing detection history.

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

`tests/test_alerts.py` covers the alert sound system: human, animal and mixed detections play the selected sound; vehicles and empty frames never play a sound; cooldown stops repeated sounds; mute, sound switch and zero volume stop playback while the on-screen alert still shows; preview playback works; volume-scaled WAV creation; sound selection and volume/mute persistence across a database restart; and the built-in local sound catalog.

---

## 12. Hardware Setup Guide (ESP32-CAM + PIR)

> **Hardware integration is not functional in this version.**
> The ESP32 controller is a placeholder only. SFIDS does not yet receive motion events or images from the ESP32-CAM. Simulation mode and the laptop webcam are the working features. The same guide is available in the app on the **Hardware Setup Guide** page.

### 12.1 Parts

| Part | Quantity | Purpose |
|---|---|---|
| ESP32-CAM (AI Thinker) with OV2640 camera | 1 | Camera and controller board |
| ESP32-CAM-MB USB programmer | 1 | Connects the board to a computer for firmware upload |
| HC-SR501 PIR motion sensor | 1 | Detects motion near the monitored area |
| MicroSD card, 4-32 GB, FAT32 (optional) | 1 | Local image storage on the board |
| 5 V power supply, 2 A or more | 1 | Stable power for the ESP32-CAM |
| Jumper wires, female to female | 6 or more | Connect the PIR, buzzer and power |
| USB data cable | 1 | Connects the ESP32-CAM-MB to the computer |
| Active buzzer with transistor or module (optional) | 1 | Local sound at the farm |
| Waterproof enclosure (optional) | 1 | Protects the board outdoors |

### 12.2 PIR and power connections

| From | To ESP32-CAM | Wire color (example) | Notes |
|---|---|---|---|
| HC-SR501 VCC | 5V | Red | Use 5 V from the supply. The PIR accepts 4.5-20 V. |
| HC-SR501 GND | GND | Black | Common ground for all parts. |
| HC-SR501 OUT | GPIO13 | Green | Motion signal. PIR OUT is 3.3 V logic and is safe for the ESP32. |
| Buzzer module IN (optional) | GPIO14 | Amber | Use a buzzer module or an NPN transistor. Never drive a bare buzzer directly from a GPIO pin. |
| Buzzer module VCC and GND (optional) | 5V and GND | Red and black | Use the same 5 V supply and a common ground. |

Wiring diagram: open the **Hardware Setup Guide** page in the app for a clear diagram with all pins and wire colors.

**Power and GPIO precautions:**

- Power the ESP32-CAM from its **5V** and **GND** pins with a 5 V supply rated at least **2 A**. The 3.3V pin is not a power input for the board.
- Do not use the external 5 V supply and the USB programmer at the same time. Unplug the programmer before you connect the external supply.
- Connect all grounds together: ESP32-CAM GND, HC-SR501 GND and buzzer supply GND.
- Weak supplies or long thin wires can cause brownout resets (the board restarts again and again).
- The HC-SR501 needs about 30-60 seconds to warm up after power on. It can trigger without motion during warm-up.
- GPIO13 is used for the PIR signal. A MicroSD card in 4-bit mode also uses GPIO13. Use SD 1-bit mode in the firmware, or do not use the SD card together with the PIR.
- Do not use these pins for the PIR or buzzer: GPIO0 (boot and camera clock), GPIO16 (PSRAM), GPIO4 (flash LED), GPIO12 and GPIO15 (boot straps), GPIO1 and GPIO3 (USB serial). The camera uses internal pins; do not reassign them.
- The PIR has two small knobs. **Time** sets how long OUT stays high after motion. **Sensitivity** sets the detection range.

### 12.3 Software setup (Arduino IDE)

1. Install **Arduino IDE 2.x** from `arduino.cc`.
2. Add the ESP32 board package: **File > Preferences > Additional boards manager URLs** and add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`. Then open **Tools > Board > Boards Manager**, search for `esp32` by Espressif Systems and install it.
3. Select the board: **Tools > Board > ESP32 Arduino > AI Thinker ESP32-CAM**.
4. Plug the ESP32-CAM into the **ESP32-CAM-MB** programmer. Connect the programmer to the computer with a USB **data** cable. Select the new COM port in **Tools > Port**.
5. Set **Tools > Upload Speed** to `115200`. Use `921600` only if your cable is reliable.
6. Put the board in upload mode: press and hold the **IO0** button on the programmer, press and release **RST**, then release **IO0**. If your board has no buttons, connect GPIO0 to GND with a jumper wire.
7. Open the firmware sketch and click **Upload**. Wait for the message `Done uploading`.
8. Press **RST** once to run the firmware. Remove the GPIO0 to GND jumper wire if you added one.
9. Open the **Serial Monitor** at `115200` baud to see messages and the board IP address.
10. Test the PIR first with the PIR test sketch on the **Hardware Setup Guide** page (reads GPIO13). Then flash the camera firmware, for example the **CameraWebServer** example (board: AI Thinker ESP32-CAM, with your Wi-Fi name and password).

### 12.4 Test the PIR and camera

- PIR: wait 60 seconds for warm-up. Move your hand in front of the PIR dome. The small LED on the PIR lights up, and Serial Monitor shows `Motion detected!`.
- PIR: if there is no trigger, turn the sensitivity knob clockwise a little and test again.
- Camera: open Serial Monitor at 115200 baud and note the board IP address (for example `192.168.1.50`). The board and the laptop must use the same Wi-Fi network.
- Camera: open `http://<esp32-ip>/` in a browser. For the standard CameraWebServer example, the stream is at `http://<esp32-ip>:81/stream`.

### 12.5 Switch between Simulation Mode and Real Hardware Mode

**Working setup now (keep Simulation Mode ON):**

1. Open **Settings** and keep **Simulation Mode** selected. Click **Save Settings**.
2. Open **Live Monitoring** or **Hardware Simulation** and click **Start Monitoring**.
3. Click **Simulate PIR Motion**. The app captures a frame from the laptop webcam and runs the same AI detection, database and alert steps.

**How to change the mode setting in the app:**

1. Open **Settings**.
2. In **Detection and Capture**, clear the **Simulation Mode** checkbox.
3. Click **Save Settings**.
4. The sidebar badge changes to **HARDWARE**, and the banner shows **Hardware mode (placeholder)**.
5. In this version, the simulated PIR and laptop webcam are still used when the mode is off. The app shows a warning that ESP32 hardware support is a placeholder only. Select **Simulation Mode** again to remove the warning.

**Future connection plan (not implemented):** the firmware will send each JPEG capture to the laptop over local Wi-Fi after a PIR trigger, and the app will pass that image through the same YOLO pipeline. No cloud service is needed.

### 12.6 Hardware troubleshooting

| Problem | What to check |
|---|---|
| Board not found by the computer | Use a USB **data** cable, not a charge-only cable. Install the USB-to-serial driver for the programmer (for example CH340 or CP2102). Try another USB port. |
| Upload fails or stops at `Connecting...` | Put the board in upload mode again: hold IO0, press RST, release IO0. Lower the upload speed to 115200. Check the selected COM port. |
| PIR triggers all the time | Wait 60 seconds after power on. Turn the sensitivity knob counter-clockwise a little. Keep the sensor away from heat, sunlight and moving curtains. |
| PIR never triggers | Check the VCC, GND and OUT wires. Turn the sensitivity knob clockwise. Check that OUT goes to GPIO13 and the sketch reads GPIO13. |
| Board restarts again and again | Use a 5 V supply rated 2 A or more. Use short, thick wires. Unplug the USB programmer when the external supply is connected. |
| Camera image is missing or dark | Check the camera ribbon cable and connector. Select the AI Thinker ESP32-CAM board. Do not reassign camera pins. |
| No text in Serial Monitor | Set the baud rate to **115200**. Press RST after opening the Serial Monitor. Check the correct COM port. |
| MicroSD card does not work with the PIR | The SD card in 4-bit mode uses GPIO13. Use SD 1-bit mode in the firmware, or remove the SD card. |
| No sound from the buzzer | Use an active buzzer module or a transistor driver. Check the module VCC and GND. Do not connect a bare buzzer directly to a GPIO pin. |

---

## 13. Future ESP32 Integration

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

## 14. Project Structure

```text
Smart-Farm-Detection/            (this project folder)
├── app.py                       Streamlit dashboard (7 pages)
├── setup_model.py               One-time offline model download
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml              Light farm theme, telemetry off, upload limit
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
├── assets/sounds/               Built-in alert WAV files (generated automatically): chime, alert, bird, bell
├── sample_images/               Test images
└── tests/
    ├── conftest.py
    ├── test_camera.py (tests/test_simulation.py)
    ├── test_detection.py
    ├── test_decision_engine.py
    ├── test_database.py
    ├── test_alerts.py
    └── test_event_manager cases (inside test_detection.py)
```

---

## 15. Troubleshooting

| Problem | Solution |
|---|---|
| Camera will not open | Close other apps using the webcam, or change **Camera Device Index** in Settings. Upload testing still works. |
| "AI model file is missing" | Run `python setup_model.py` once while online, or use **Settings → Download / Load Model**. |
| Model download fails | Check the internet connection and run `python setup_model.py` again. |
| `No module named streamlit` | Activate the virtual environment first: `venv\Scripts\activate`. |
| No alert sound | Windows only; check **Alert Sound Settings** in Settings: sound switch on, not muted, volume above 0. Use **Play Preview** to test each sound. Sounds play only for humans and animals, not for vehicles or other objects. On-screen alerts still work. |
| Hardware does not connect | The ESP32 controller is a placeholder only in this version. See **Hardware Setup Guide** in the app or Section 12 for wiring, upload and test steps. |
| Import or package errors | Reinstall: `pip install -r requirements.txt`. |

No cloud APIs, paid services or internet connections are used during normal operation.
