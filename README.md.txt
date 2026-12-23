# 🌾 Smart Farm Intrusion Detection System (SFIDS)

An offline-first, AI-powered farm monitoring system designed to detect humans and animals entering agricultural fields using motion detection, image acquisition, computer vision, and deep learning.

The system aims to help farmers identify potential intrusions, monitor farm activity, and receive alerts without depending on cloud services or continuous internet connectivity.

---

## 1. Project Overview

The Smart Farm Intrusion Detection System uses computer vision and AI to monitor agricultural fields.

The primary objective is to:

- Detect movement within a farm field.
- Automatically capture images when movement occurs.
- Identify humans and animals using AI.
- Classify detected objects.
- Count detected animals and humans.
- Store detection records locally.
- Generate alerts when intrusions are detected.
- Operate independently without cloud services.

### Development Approach

The project will initially be developed as a software prototype.

Since physical hardware is not currently available, laptop hardware and software simulations will be used.

Later, physical components such as ESP32-CAM and PIR sensors will be integrated into the existing architecture.

---

## 2. Main Objectives

1. Develop an offline farm monitoring application.
2. Implement motion detection.
3. Capture images automatically.
4. Integrate AI-based human and animal detection.
5. Identify different animal categories.
6. Maintain a local detection history.
7. Generate real-time local alerts.
8. Support future hardware integration.
9. Minimize hardware and operational costs.

---

## 3. System Architecture

### Proposed Workflow

```text
       FARM ENVIRONMENT
              |
              v
       MOTION DETECTION
              |
              v
       PIR SENSOR / SIMULATOR
              |
              v
         CAMERA MODULE
              |
              v
        IMAGE CAPTURE
              |
              v
       IMAGE PROCESSING
              |
              v
         YOLO AI MODEL
              |
              v
       OBJECT DETECTION
              |
       +------+------+
       |             |
       v             v
     HUMAN         ANIMAL
       |             |
       +------+------+
              |
              v
        DECISION ENGINE
              |
       +------+------+
       |             |
       v             v
   LOCAL ALERT    DATABASE
                     |
                     v
               DETECTION HISTORY
```

### Offline Architecture

All primary processing will happen locally.

The application must not depend on:

- Cloud AI APIs.
- Cloud databases.
- Internet-based image processing.
- Paid external services.
- Remote authentication services.

Internet access may be required during initial software and AI model installation. Normal operation and AI inference must work offline afterward.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| OpenCV | Image processing and camera access |
| YOLO | Object detection |
| PyTorch | Deep learning inference |
| SQLite | Local database |
| NumPy | Image and numerical processing |
| Pillow | Image handling |

All technologies should be selected with offline operation and compatibility in mind.

---

## 5. Main Application Modules

### 5.1 Dashboard

The dashboard provides an overview of farm monitoring activities.

Display:

- Total intrusion events.
- Total human detections.
- Total animal detections.
- Total unidentified objects.
- Latest detection.
- Camera status.
- AI model status.
- Monitoring status.

Include recent detection activity and captured image previews.

### 5.2 Live Monitoring

Provide a live camera monitoring interface.

Features:

- Display laptop webcam feed.
- Start and stop monitoring.
- Capture images manually.
- Detect motion.
- Display detected objects.
- Show bounding boxes.
- Display confidence percentages.

### 5.3 Motion Detection

Initially, motion detection will be simulated using software.

Features:

- Simulate movement.
- Simulate no movement.
- Trigger image capture.
- Prevent repeated captures.
- Configure detection cooldown.

Later, integrate the HC-SR501 PIR sensor.

### 5.4 AI Object Detection

Integrate a pretrained YOLO model.

Initial detection categories:

**Humans**
- Person.

**Animals**
- Dog.
- Cat.
- Cow.
- Sheep.
- Horse.
- Bird.
- Elephant.
- Bear.

The initial model will use its available pretrained classes.

Custom animal species, including regional wildlife such as wild boars and monkeys, may require additional model training.

Features:

- Multiple object detection.
- Bounding box generation.
- Confidence scoring.
- Object counting.
- Human and animal classification.
- Configurable confidence threshold.

Default confidence threshold: 45%.

### 5.5 Decision Engine

The decision engine determines whether an intrusion event has occurred.

Rules:

- Human detected → Human intrusion.
- Animal detected → Animal intrusion.
- Multiple objects detected → Record individual objects and total count.
- Human and animal detected together → Record both categories.
- No relevant object detected → No relevant intrusion.

Implement duplicate-event prevention.

### 5.6 Detection History

Store all detection events locally.

Display:

- Captured image.
- Object category.
- Object name.
- Confidence score.
- Number of detected objects.
- Detection timestamp.
- Event source.

Include category and date filters.

### 5.7 Local Alert System

Generate alerts when relevant objects are detected.

Examples:

- Human intrusion detected.
- Animal intrusion detected.
- Multiple animals detected.

Use local notifications and optional sound alerts.

No cloud notification service is required.

### 5.8 Hardware Simulation

Provide a dedicated interface for testing without physical components.

Features:

- Simulate PIR activation.
- Simulate no movement.
- Trigger camera capture.
- Test human detection.
- Test animal detection.
- Upload sample images.
- View detection results.

Clearly indicate that the application is running in simulation mode.

---

## 6. Hardware Integration Plan

Physical hardware will be integrated in future development phases.

| Component | Purpose |
|---|---|
| ESP32-CAM | Image capture |
| OV2640 camera | Camera module |
| HC-SR501 PIR | Motion detection |
| MicroSD card | Local image storage |
| 5V power supply | Power source |
| IR illuminator | Nighttime image capture |
| Waterproof enclosure | Outdoor protection |
| Solar panel | Independent power supply |

### Hardware Integration Architecture

```text
       HC-SR501 PIR
              |
              v
          ESP32-CAM
              |
              v
        IMAGE CAPTURE
              |
              v
         LOCAL STORAGE
              |
              v
      COMPUTER / EDGE DEVICE
              |
              v
          YOLO MODEL
              |
              v
       OBJECT CLASSIFICATION
```

The ESP32-CAM will handle motion-triggered image acquisition.

A separate processing device will perform AI inference.

Communication should work over a local connection without requiring internet access.

---

## 7. Project Directory Structure

```text
Smart-Farm-Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── hardware/
│   ├── __init__.py
│   ├── base_sensor.py
│   ├── base_camera.py
│   ├── simulated_pir.py
│   ├── simulated_camera.py
│   └── esp32_controller.py
│
├── detection/
│   ├── __init__.py
│   ├── image_processing.py
│   ├── object_detection.py
│   └── classification.py
│
├── core/
│   ├── __init__.py
│   ├── decision_engine.py
│   └── event_manager.py
│
├── database/
│   ├── __init__.py
│   └── db.py
│
├── alerts/
│   ├── __init__.py
│   └── local_alert.py
│
├── simulation/
│   ├── __init__.py
│   └── simulation_manager.py
│
├── utils/
│   ├── __init__.py
│   └── config.py
│
├── models/
│
├── captured_images/
│
├── assets/
│   └── sounds/
│
└── tests/
    ├── test_camera.py
    ├── test_detection.py
    ├── test_database.py
    └── test_decision_engine.py
```

---

## 8. Database Design

Use SQLite for persistent local storage.

### Detection Events

| Field | Description |
|---|---|
| event_id | Unique event identifier |
| timestamp | Detection date and time |
| event_type | Human / Animal / Other |
| object_class | Detected object |
| confidence | AI confidence score |
| object_count | Number of objects |
| image_path | Saved image location |
| source | Webcam / ESP32 / Simulation |
| detection_status | Detection result |

### System Settings

Store:

- Confidence threshold.
- Camera device index.
- Detection cooldown.
- Image storage location.
- Alert sound preference.
- Simulation mode.
- Automatic image capture.

---

## 9. Development Roadmap

Development will follow these phases.

| Phase | Development | Expected Result |
|---|---|---|
| 1 | Dashboard and UI | Functional application interface |
| 2 | Hardware simulation | Simulated motion detection |
| 3 | Webcam integration | Automatic image capture |
| 4 | OpenCV integration | Image processing |
| 5 | YOLO integration | Human and animal detection |
| 6 | Classification | Object categorization |
| 7 | SQLite integration | Local detection history |
| 8 | Alert system | Local intrusion notifications |
| 9 | Hardware integration | ESP32-CAM and PIR support |
| 10 | Night vision | Nighttime monitoring |
| 11 | Solar integration | Independent power |
| 12 | Optimization | Reliable standalone operation |

---

## 10. Installation

### Requirements

- Windows 10 or Windows 11.
- Python 3.11 or compatible version.
- Laptop webcam (optional for image-upload testing).
- At least 8GB RAM recommended.

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

The application should open in your browser.

---

## 11. Offline Operation

The application must support completely local processing.

Initial setup:

1. Install Python dependencies.
2. Download the pretrained YOLO model.
3. Store the model inside the models directory.
4. Verify that the model loads successfully.
5. Test inference without internet access.

Normal operation:

- Local webcam access.
- Local image processing.
- Local AI inference.
- Local database.
- Local alerts.
- Local image storage.

No cloud connectivity should be necessary.

---

## 12. Testing Strategy

Test each module independently.

### Motion Detection

- Simulate PIR activation.
- Verify that image capture is triggered.
- Verify cooldown functionality.

### Camera

- Start webcam.
- Capture image.
- Save image.
- Verify image quality.

### AI Detection

- Test human images.
- Test animal images.
- Test multiple objects.
- Verify confidence scores.
- Verify bounding boxes.

### Database

- Insert detection events.
- Retrieve records.
- Filter records.
- Delete records.

### Offline Testing

- Disconnect internet.
- Launch the application.
- Load the local AI model.
- Test object detection.
- Verify local storage.

---

## 13. Future Enhancements

Potential future features:

1. Animal species identification.
2. Human and animal counting.
3. Multiple camera support.
4. Nighttime animal detection.
5. Solar-powered operation.
6. Detection zone configuration.
7. Historical intrusion analytics.
8. Local mobile dashboard.
9. Edge AI processing.
10. Custom wildlife detection model.

---

## 14. Project Goals

The final objective is to create a low-cost, intelligent and independent farm monitoring system.

The system should:

- Detect humans and animals entering farms.
- Capture evidence automatically.
- Identify intruders using AI.
- Store all information locally.
- Alert farmers about intrusions.
- Operate without internet connectivity.
- Support affordable hardware.
- Work reliably in outdoor agricultural environments.

**Project Name:** Smart Farm Intrusion Detection System (SFIDS)

**Development Approach:** Software-first, hardware integration later.

**Primary Language:** Python.

**Operating Mode:** Offline-first.

**Target Platform:** Windows during development, followed by standalone edge hardware deployment.