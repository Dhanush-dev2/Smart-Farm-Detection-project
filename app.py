"""SFIDS - Smart Farm Intrusion Detection System (Streamlit dashboard).

Offline-first farm monitoring prototype. Runs with a laptop webcam and a
simulated PIR sensor. The architecture is ready for future ESP32-CAM and real
PIR hardware (see hardware/esp32_controller.py).
"""
from __future__ import annotations

from datetime import date, datetime
from html import escape as esc
from pathlib import Path
from typing import Any

import streamlit as st

from backend.client import BackendClient
from core.event_manager import EventManager
from database.db import Database, DatabaseError, EventRecord
from detection.classification import CATEGORY_COLORS_HEX
from detection.image_processing import ImageProcessingError, bgr_to_rgb, load_image
from detection.object_detection import clear_detector_cache, ensure_model, get_detector
from simulation.simulation_manager import SimulationManager
from utils.config import (
    ALERT_SOUNDS,
    BASE_DIR,
    DEFAULT_ALERT_SOUND,
    DEFAULT_SETTINGS,
    ensure_directories,
    resolve_path,
    resolve_sound_name,
)

PAGES = [
    "Dashboard",
    "Live Monitoring",
    "AI Detection",
    "Detection History",
    "Hardware Simulation",
    "Hardware Setup Guide",
    "Settings",
]

# ---------------------------------------------------------------------------
# Page config and cached resources
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SFIDS | Smart Farm Intrusion Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_db() -> Database:
    ensure_directories()
    return Database()


@st.cache_resource(show_spinner=False)
def get_manager() -> SimulationManager:
    """Create one shared simulation manager (caches the YOLO model too)."""
    ensure_directories()
    db = get_db()
    detector = get_detector(
        db.get_model_path(), db.get_float("confidence_threshold", 0.45)
    )
    event_manager = EventManager(db=db, detector=detector)
    return SimulationManager(db=db, event_manager=event_manager)


# ---------------------------------------------------------------------------
# Styling (light, child-friendly farm theme: soft green, light blue, white,
# gentle yellow accents, rounded cards, system fonts only)
# ---------------------------------------------------------------------------
CSS = """
:root {
  --bg: #f5faf5; --panel: #ffffff; --panel2: #eef6ef; --border: #d7e8da;
  --text: #22352b; --muted: #5e7a68; --green: #3a9b5c; --blue: #2f7fc1;
  --pink: #d9537a; --cyan: #2e8fa8; --amber: #c98a1b; --purple: #7b6bc9;
  --yellow: #f6d55c;
}
html, body, [class*="css"] { font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif; }
.stApp { background: #f5faf5; color: #22352b; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding: 1.4rem 2.2rem 3rem 2.2rem; max-width: 1480px; }
h1, h2, h3, h4, h5 { color: #22352b !important; letter-spacing: -0.01em; }

/* Sidebar */
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #d7e8da; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  display: flex; align-items: center; width: 100%; padding: 9px 12px; margin: 0;
  border-radius: 12px; border: 1px solid transparent; cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #f0f8f2; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: #eaf6ee; border-color: #9fd3b0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #2c7a45 !important; font-weight: 700; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 0.94rem; color: #33495a; }
[data-testid="stSidebar"] [role="radiogroup"] input { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] div[data-testid="stMarkdownContainer"] { width: 100%; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  background: #ffffff; color: #2f7f4a; border: 1px solid #bfe0c9; border-radius: 12px;
  font-weight: 600; padding: 0.48rem 0.95rem; transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #3a9b5c; background: #eef8f0; color: #236a3c;
}
.stButton > button:disabled { opacity: 0.5; color: #7b9182; border-color: #d7e8da; background: #f3f7f4; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: #3a9b5c; color: #ffffff; border-color: #3a9b5c; font-weight: 700;
}
.stButton > button[kind="primary"]:hover { background: #2f8a4e; color: #ffffff; }

/* Inputs */
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
  background: #ffffff !important; color: #22352b !important; border-color: #cfe3d3 !important;
  border-radius: 10px !important;
}
.stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div {
  background: #ffffff !important; border-color: #cfe3d3 !important; color: #22352b !important;
  border-radius: 10px !important;
}
[data-testid="stFileUploader"] section {
  background: #fbfdfb; border: 1px dashed #b9d9c1; border-radius: 14px; padding: 1rem;
}
[data-testid="stFileUploader"] section:hover { border-color: #3a9b5c; }
[data-testid="stExpander"] { background: #ffffff; border: 1px solid #d7e8da; border-radius: 14px; }
[data-testid="stExpander"] summary { color: #2f7f4a; font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #d7e8da !important; border-radius: 16px !important; background: rgba(255,255,255,0.7); }
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: #d7e8da; }

/* Custom components */
.sf-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
.sf-logo { width: 40px; height: 40px; border-radius: 12px; background: #eaf6ee;
  border: 1px solid #bfe0c9; display: flex; align-items: center; justify-content: center; font-size: 1.25rem; }
.sf-brand-title { font-size: 1.24rem; font-weight: 800; color: #22352b; letter-spacing: 0.02em; line-height: 1.1; }
.sf-brand-sub { font-size: 0.72rem; color: #5e7a68; letter-spacing: 0.04em; text-transform: uppercase; }
.sf-header { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  padding-bottom: 14px; margin-bottom: 16px; border-bottom: 1px solid #d7e8da; }
.sf-title { font-size: 1.85rem; font-weight: 800; margin: 0; line-height: 1.15; color: #22352b; }
.sf-subtitle { color: #5e7a68; margin-top: 4px; font-size: 0.95rem; }
.sf-badge-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.sf-badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.68rem;
  font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; border: 1px solid; white-space: nowrap; }
.sf-badge.green { color: #2c7a45; border-color: #a7d8b6; background: #eaf6ee; }
.sf-badge.pink { color: #b84067; border-color: #f2b8c9; background: #fdeef2; }
.sf-badge.cyan { color: #237a92; border-color: #a9dbe7; background: #e9f5f9; }
.sf-badge.amber { color: #9c6b12; border-color: #f1d69a; background: #fdf6e3; }
.sf-badge.red { color: #b33a3a; border-color: #f0b3b3; background: #fdeeee; }
.sf-badge.gray { color: #5e7a68; border-color: #d7e8da; background: #f3f7f4; }
.sf-card { background: #ffffff; border: 1px solid #dcebdf; border-radius: 16px; padding: 16px 18px;
  margin-bottom: 12px; box-shadow: 0 3px 10px rgba(34,53,43,0.06); }
.sf-card.accent-green { border-top: 4px solid #3a9b5c; }
.sf-card.accent-pink { border-top: 4px solid #e2718f; }
.sf-card.accent-cyan { border-top: 4px solid #4aa3bd; }
.sf-card.accent-amber { border-top: 4px solid #e5b23c; }
.sf-card.accent-purple { border-top: 4px solid #9a8ad9; }
.sf-label { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.09em; color: #5e7a68; font-weight: 700; }
.sf-value { font-size: 2.05rem; font-weight: 800; line-height: 1.1; margin-top: 7px; color: #22352b;
  font-family: Consolas, "Courier New", monospace; }
.sf-value.green { color: #2f8a4e; } .sf-value.pink { color: #c94b72; }
.sf-value.cyan { color: #2e8fa8; } .sf-value.amber { color: #b57a12; }
.sf-value.small { font-size: 1.28rem; }
.sf-value.white { color: #22352b; }
.sf-sub { font-size: 0.84rem; color: #5e7a68; margin-top: 5px; line-height: 1.5; }
.sf-section-title { font-size: 1.05rem; font-weight: 700; margin: 22px 0 8px 0; color: #22352b;
  display: flex; align-items: center; gap: 8px; }
.sf-section-title::before { content: ""; width: 5px; height: 17px; border-radius: 3px; background: #3a9b5c; display: inline-block; }
.sf-empty { border: 1px dashed #c7dfcf; border-radius: 16px; padding: 26px 18px; text-align: center;
  color: #5e7a68; background: #fbfdfb; font-size: 0.93rem; }
.sf-kv { display: flex; justify-content: space-between; gap: 12px; padding: 6px 0;
  border-bottom: 1px solid #e6f0e8; font-size: 0.89rem; }
.sf-kv:last-child { border-bottom: none; }
.sf-kv > span:first-child { color: #5e7a68; flex-shrink: 0; }
.sf-kv > span:last-child { color: #22352b; text-align: right; word-break: break-word; }
.sf-alert { border-radius: 16px; padding: 14px 18px; margin: 4px 0 14px 0; border: 1px solid; }
.sf-alert.human { background: #fdf0f4; border-color: #f0b6c7; }
.sf-alert.animal { background: #edf8f0; border-color: #a9d8b8; }
.sf-alert-title { font-size: 1.02rem; font-weight: 800; letter-spacing: 0.03em; color: #22352b; }
.sf-alert-msg { margin-top: 4px; font-size: 0.94rem; color: #22352b; font-weight: 600; }
.sf-mode-banner { border-radius: 12px; padding: 11px 14px; margin: 0 0 14px 0;
  border: 1px solid #f0d48f; background: #fdf6e3;
  color: #7a5a13; font-size: 0.87rem; line-height: 1.5; }
.sf-mode-banner b { color: #9c6b12; letter-spacing: 0.05em; }
.sf-mode-banner.hardware { border-color: #a9d5e3; background: #eaf5fa; color: #23657a; }
.sf-det-row { display: grid; grid-template-columns: 1.3fr auto auto; gap: 10px; align-items: center;
  padding: 6px 0; border-bottom: 1px solid #e6f0e8; font-size: 0.87rem; }
.sf-det-row:last-child { border-bottom: none; }
.sf-table { border: 1px solid #dcebdf; border-radius: 16px; overflow: hidden; background: #ffffff;
  box-shadow: 0 3px 10px rgba(34,53,43,0.05); }
.sf-tr { display: grid; grid-template-columns: 1.35fr 1.45fr 1.35fr 0.65fr 0.55fr 1.35fr; gap: 10px;
  padding: 10px 14px; border-bottom: 1px solid #edf4ee; font-size: 0.86rem; align-items: center; color: #22352b; }
.sf-tr:last-child { border-bottom: none; }
.sf-tr.sf-th { background: #f1f8f3; color: #5e7a68; font-size: 0.68rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.08em; }
.sf-mono { font-family: Consolas, "Courier New", monospace; font-size: 0.83rem; }
.sf-image-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px;
  margin-top: 4px; font-size: 0.77rem; color: #5e7a68; }
.sf-gallery-img { border-radius: 12px; border: 1px solid #dcebdf; overflow: hidden; }
.sf-chip { display: inline-block; padding: 2px 8px; border-radius: 8px; font-size: 0.75rem;
  border: 1px solid #d7e8da; background: #f1f8f3; color: #3c5a49; margin: 0 4px 4px 0; }

/* Notes and hardware guide */
.sf-note { border-radius: 14px; padding: 13px 17px; margin: 6px 0 14px 0; border: 1px solid #f0d48f;
  background: #fff9e6; color: #6b5212; font-size: 0.92rem; line-height: 1.55; }
.sf-note b { color: #8a6a14; }
.sf-note.info { border-color: #a9d5e3; background: #eef8fc; color: #235a6b; }
.sf-note.info b { color: #1c5060; }
.sf-note.warn { border-color: #f0b6c7; background: #fdf0f4; color: #8a2f4b; }
.sf-note.warn b { color: #7a2640; }
.sf-wire-box { background: #ffffff; border: 1px solid #dcebdf; border-radius: 16px; padding: 12px;
  margin-bottom: 12px; box-shadow: 0 3px 10px rgba(34,53,43,0.05); overflow-x: auto; }
.sf-wire-box svg { display: block; width: 100%; height: auto; min-width: 660px; }
.sf-guide-list { margin: 6px 0 12px 0; padding-left: 22px; color: #22352b; font-size: 0.94rem; line-height: 1.65; }
.sf-guide-list li { margin-bottom: 5px; }
.sf-guide-code { background: #eef6ef; border: 1px solid #d7e8da; border-radius: 12px; padding: 12px 14px;
  font-family: Consolas, "Courier New", monospace; font-size: 0.82rem; color: #22352b;
  white-space: pre; overflow-x: auto; line-height: 1.55; }
@media (max-width: 980px) {
  .block-container { padding: 0.9rem 1rem 2.5rem 1rem; }
  .sf-tr { grid-template-columns: 1.3fr 1.2fr 0.8fr 0.5fr; }
  .sf-tr > :nth-child(3), .sf-tr > :nth-child(6) { display: none; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def badge(text: Any, color: str = "green") -> str:
    return f'<span class="sf-badge {color}">{esc(str(text))}</span>'


def card(label: str, value: Any, sub: str = "", accent: str = "green",
         value_class: str | None = None) -> str:
    vc = accent if value_class is None else value_class
    sub_html = f'<div class="sf-sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="sf-card accent-{accent}">'
        f'<div class="sf-label">{esc(label)}</div>'
        f'<div class="sf-value {vc}">{esc(str(value))}</div>{sub_html}</div>'
    )


def render_cards(cards: list[str]) -> None:
    if not cards:
        return
    cols = st.columns(len(cards), gap="medium")
    for col, item in zip(cols, cards):
        with col:
            st.markdown(item, unsafe_allow_html=True)


def show_image(image: Any, caption: str | None = None) -> None:
    """Display an image with a width argument that works on old and new Streamlit."""
    try:
        st.image(image, caption=caption, width="stretch")
    except Exception:
        try:
            st.image(image, caption=caption, use_container_width=True)
        except Exception:
            st.image(image, caption=caption)


def page_header(title: str, subtitle: str, badges_html: str = "") -> None:
    st.markdown(
        f'<div class="sf-header"><div><div class="sf-title">{esc(title)}</div>'
        f'<div class="sf-subtitle">{esc(subtitle)}</div></div>'
        f'<div class="sf-badge-row">{badges_html}</div></div>',
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f'<div class="sf-section-title">{esc(text)}</div>', unsafe_allow_html=True)


def mode_badge_html() -> str:
    db = get_db()
    if db.get_bool("simulation_mode", True):
        return badge("Simulation mode", "amber")
    return badge("Hardware mode (placeholder)", "cyan")


def event_type_color(event_type: str) -> str:
    if event_type in ("HUMAN_INTRUSION", "MIXED_INTRUSION"):
        return "pink"
    if event_type == "ANIMAL_INTRUSION":
        return "green"
    return "cyan"


def event_type_badge(event_type: str, status: str = "") -> str:
    text = status or event_type.replace("_", " ")
    return badge(text, event_type_color(event_type))


def category_badge_class(category: str) -> str:
    return {"HUMAN": "pink", "ANIMAL": "green"}.get(category, "cyan")


def rerun_app() -> None:
    """Rerun the whole app (also when called from inside a fragment)."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def push_result(result: dict[str, Any], state_key: str) -> None:
    """Remember a result and its alert in session state for display after rerun."""
    st.session_state[state_key] = result
    alert = result.get("alert")
    if alert:
        st.session_state["latest_alert"] = alert


def render_alert_box(alert: dict[str, Any]) -> None:
    human = int(alert.get("human_count", 0))
    animal = int(alert.get("animal_count", 0))
    if human and animal:
        title, cls, color = "HUMAN + ANIMAL INTRUSION ALERT", "human", CATEGORY_COLORS_HEX["HUMAN"]
    elif human:
        title, cls, color = "HUMAN INTRUSION ALERT", "human", CATEGORY_COLORS_HEX["HUMAN"]
    else:
        title, cls, color = "ANIMAL INTRUSION ALERT", "animal", CATEGORY_COLORS_HEX["ANIMAL"]
    st.markdown(
        f'<div class="sf-alert {cls}">'
        f'<div class="sf-alert-title" style="color:{color}">&#9888; {esc(title)}</div>'
        f'<div class="sf-alert-msg">{esc(alert.get("message", ""))}</div>'
        f'<div class="sf-sub">Category: {esc(alert.get("category", ""))} &nbsp;&middot;&nbsp; '
        f'Objects detected: {int(alert.get("object_count", 0))} '
        f'(humans {human}, animals {animal}) &nbsp;&middot;&nbsp; {esc(alert.get("timestamp", ""))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_global_alert() -> None:
    alert = st.session_state.get("latest_alert")
    if not alert:
        return
    left, right = st.columns([0.88, 0.12])
    with left:
        render_alert_box(alert)
    with right:
        if st.button("Dismiss alert", key="dismiss_alert", width="stretch"):
            st.session_state.pop("latest_alert", None)
            rerun_app()


def render_result_block(result: dict[str, Any] | None) -> None:
    """Show annotated image, detections and decision info for a pipeline result."""
    if not result:
        return
    if not result.get("success"):
        st.error(result.get("error") or "Processing failed.")
        return
    decision = result.get("decision") or {}
    detections = result.get("detections") or []
    alert = result.get("alert")
    if alert:
        render_alert_box(alert)
    if result.get("suppressed"):
        st.warning(
            "Duplicate event suppressed by the cooldown period. "
            + str(decision.get("reason", ""))
        )
    elif decision.get("object_count", 0) == 0:
        st.info("No objects were detected above the confidence threshold.")

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        if result.get("annotated") is not None:
            show_image(bgr_to_rgb(result["annotated"]), caption="Annotated detection result")
    with right:
        det_rows = ""
        for det in detections:
            cat = str(det.get("category", "OTHER"))
            color = CATEGORY_COLORS_HEX.get(cat, "#66d9ef")
            det_rows += (
                f'<div class="sf-det-row">'
                f'<span style="font-weight:600">{esc(str(det.get("class_name", "?")))}</span>'
                f'{badge(cat, category_badge_class(cat))}'
                f'<span class="sf-mono" style="color:{color}">'
                f'{float(det.get("confidence", 0.0)) * 100:.0f}%</span></div>'
            )
        if not det_rows:
            det_rows = '<div class="sf-sub">No objects above the confidence threshold.</div>'

        if result.get("event_id"):
            ev = result.get("event") or {}
            event_line = f"Event #{result['event_id']} at {ev.get('timestamp', '')}"
        elif result.get("suppressed"):
            event_line = "Not recorded (duplicate within cooldown)"
        elif decision.get("should_record") is False:
            event_line = "Not recorded"
        else:
            event_line = "-"
        image_line = result.get("image_path") or (
            "Not saved" if decision.get("should_record") else "-"
        )
        st.markdown(
            '<div class="sf-card">'
            '<div class="sf-label">Detection Result</div>'
            f'<div style="margin:8px 0 10px 0">{event_type_badge(decision.get("event_type", ""), decision.get("detection_status", ""))}</div>'
            f'<div class="sf-kv"><span>Humans / Animals / Other</span><span>'
            f'{decision.get("human_count", 0)} / {decision.get("animal_count", 0)} / {decision.get("other_count", 0)}</span></div>'
            f'<div class="sf-kv"><span>Objects</span><span>{esc(decision.get("object_class") or "-")}</span></div>'
            f'<div class="sf-kv"><span>Max confidence</span><span>{float(decision.get("confidence", 0.0)) * 100:.0f}%</span></div>'
            f'<div class="sf-kv"><span>Inference time</span><span>{result.get("inference_ms", 0)} ms</span></div>'
            f'<div class="sf-kv"><span>Record</span><span>{esc(event_line)}</span></div>'
            f'<div class="sf-kv"><span>Image file</span><span>{esc(str(image_line))}</span></div>'
            f'<div class="sf-label" style="margin-top:12px">Detected objects</div>{det_rows}'
            '</div>',
            unsafe_allow_html=True,
        )


def flash_message(key: str, message: str, level: str = "info") -> None:
    """Store a one-shot message in session state."""
    st.session_state[key] = (level, message)


def show_flash_message(key: str) -> None:
    data = st.session_state.pop(key, None)
    if not data:
        return
    level, message = data
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)


# ---------------------------------------------------------------------------
# Backend API helpers (optional; offline local mode stays the default)
# ---------------------------------------------------------------------------
def _backend_enabled(db: Database) -> bool:
    return db.get_bool("use_backend_api", False)


def _get_backend_client(db: Database) -> BackendClient:
    url = str(db.get_setting("backend_api_url", "http://localhost:8000") or "http://localhost:8000")
    key = str(db.get_setting("backend_api_key", "") or "")
    return BackendClient(base_url=url, api_key=key)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    db = get_db()
    mgr = get_manager()
    with st.sidebar:
        st.markdown(
            '<div class="sf-brand"><div class="sf-logo">&#127806;</div>'
            '<div><div class="sf-brand-title">SFIDS</div>'
            '<div class="sf-brand-sub">Smart Farm Detection</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="margin: 10px 0 12px 0">{mode_badge_html()}</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation", PAGES, label_visibility="collapsed", key="nav_page"
        )
        st.markdown("---")
        camera_connected = mgr.camera_connected()
        model_loaded = mgr.event_manager.detector.is_loaded
        monitoring = mgr.is_monitoring()
        sim_mode = db.get_bool("simulation_mode", True)
        use_api = _backend_enabled(db)
        rows = [
            ("Mode", badge("SIMULATION", "amber") if sim_mode else badge("HARDWARE", "cyan")),
            ("Camera", badge("CONNECTED", "green") if camera_connected else badge("OFFLINE", "gray")),
            ("AI Model", badge("LOADED", "green") if model_loaded else badge("NOT LOADED", "pink")),
            ("Monitoring", badge("ACTIVE", "green") if monitoring else badge("IDLE", "gray")),
            ("Backend", badge("API ON", "cyan") if use_api else badge("LOCAL", "green")),
        ]
        status_html = "".join(
            f'<div class="sf-kv"><span>{k}</span><span>{v}</span></div>' for k, v in rows
        )
        st.markdown(
            f'<div class="sf-label" style="margin-bottom:4px">System status</div>{status_html}',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sf-sub" style="margin-top:14px">Offline-first &middot; local AI &middot; SQLite'
            "<br>v1.0 &middot; No cloud services</div>",
            unsafe_allow_html=True,
        )
    return page


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------
def page_dashboard() -> None:
    db = get_db()
    mgr = get_manager()
    try:
        stats = db.get_stats()
        recent = db.get_events(limit=8)
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")
        return

    latest: EventRecord | None = stats["latest_event"]
    model_loaded = mgr.event_manager.detector.is_loaded
    camera_connected = mgr.camera_connected()
    monitoring = mgr.is_monitoring()

    page_header(
        "Farm Monitoring Dashboard",
        "Offline AI-powered intrusion overview for your agricultural fields.",
        mode_badge_html(),
    )

    render_cards([
        card("Total Intrusion Events", stats["total_intrusions"],
             f'{stats["total_events"]} total records in database', "green"),
        card("Human Detections", stats["total_human"],
             "Persons detected across all events", "pink"),
        card("Animal Detections", stats["total_animal"],
             "Animals detected across all events", "green"),
        card("Unidentified Objects", stats["total_other"],
             "Other objects (vehicles, etc.)", "cyan"),
    ])

    section_title("System Status")
    render_cards([
        card("System Status", "OPERATIONAL", "SQLite database ready", "green",
             value_class="green"),
        card("Camera Connection", "CONNECTED" if camera_connected else "DISCONNECTED",
             ("Laptop webcam stream is active" if camera_connected
              else f"Device index {db.get_int('camera_index', 0)} - start monitoring to connect"),
             "green" if camera_connected else "amber",
             value_class="green" if camera_connected else "amber"),
        card("AI Model", "LOADED" if model_loaded else "NOT LOADED",
             (f"{mgr.event_manager.detector.model_name} (local weights)" if model_loaded
              else "Run setup_model.py or load it on the Settings page"),
             "green" if model_loaded else "pink",
             value_class="green" if model_loaded else "pink"),
        card("Monitoring Status", "ACTIVE" if monitoring else "IDLE",
             ("Simulated PIR monitoring is running" if monitoring
              else "Start monitoring on Live Monitoring or Hardware Simulation"),
             "green" if monitoring else "cyan",
             value_class="green" if monitoring else "cyan"),
    ])

    # ---------------------------------------------------------- latest event
    section_title("Latest Detection")
    if latest is None:
        st.markdown(
            '<div class="sf-empty">No detections yet. Start monitoring on the Live Monitoring '
            "page, simulate PIR motion, or upload an image on the AI Detection page.</div>",
            unsafe_allow_html=True,
        )
    else:
        left, right = st.columns([1.1, 1.6], gap="large")
        with left:
            _show_stored_image(latest.image_path, "Latest captured image")
        with right:
            status_badge = event_type_badge(latest.event_type, latest.detection_status)
            st.markdown(
                '<div class="sf-card">'
                f'<div class="sf-label">Event #{latest.event_id}</div>'
                f'<div style="margin:8px 0 10px 0">{status_badge}</div>'
                + _kv_html("Date and time", latest.timestamp)
                + _kv_html("Category", latest.detection_status)
                + _kv_html("Objects", latest.object_class or "-")
                + _kv_html("Confidence", f"{latest.confidence * 100:.0f}%")
                + _kv_html("Object count", latest.object_count)
                + _kv_html("Source", latest.source)
                + '</div>',
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------ recent activity
    section_title("Recent Detection Activity")
    if not recent:
        st.markdown(
            '<div class="sf-empty">No activity recorded yet.</div>',
            unsafe_allow_html=True,
        )
    else:
        rows_html = (
            '<div class="sf-tr sf-th"><div>Timestamp</div><div>Detection</div>'
            "<div>Objects</div><div>Confidence</div><div>Count</div><div>Source</div></div>"
        )
        for ev in recent:
            rows_html += (
                '<div class="sf-tr">'
                f'<div class="sf-mono">{esc(ev.timestamp)}</div>'
                f'<div>{event_type_badge(ev.event_type, ev.detection_status)}</div>'
                f'<div>{esc(ev.object_class or "-")}</div>'
                f'<div class="sf-mono">{ev.confidence * 100:.0f}%</div>'
                f'<div class="sf-mono">{ev.object_count}</div>'
                f'<div>{esc(ev.source or "-")}</div></div>'
            )
        st.markdown(f'<div class="sf-table">{rows_html}</div>', unsafe_allow_html=True)

    # -------------------------------------------------------- latest images
    section_title("Latest Captured Images")
    image_events = [
        ev for ev in db.get_events(limit=60)
        if ev.image_path and resolve_path(ev.image_path).exists()
    ][:6]
    if not image_events:
        st.markdown(
            '<div class="sf-empty">No captured images yet. Captured images appear here with '
            "their classification labels.</div>",
            unsafe_allow_html=True,
        )
        return
    cols = st.columns(3, gap="medium")
    for index, ev in enumerate(image_events):
        with cols[index % 3]:
            try:
                frame = load_image(resolve_path(ev.image_path))
                show_image(bgr_to_rgb(frame))
            except ImageProcessingError:
                st.warning(f"Image missing: {ev.image_path}")
                continue
            st.markdown(
                '<div class="sf-image-meta">'
                f'<span>{event_type_badge(ev.event_type, ev.detection_status)}</span>'
                f'<span>{esc(ev.object_class or "-")}</span></div>'
                f'<div class="sf-sub">{esc(ev.timestamp)} &middot; {ev.confidence * 100:.0f}% confidence</div>',
                unsafe_allow_html=True,
            )


def _kv_html(label: str, value: Any) -> str:
    return (
        f'<div class="sf-kv"><span>{esc(str(label))}</span>'
        f'<span>{esc(str(value))}</span></div>'
    )


def _show_stored_image(image_path: str, caption: str) -> None:
    if not image_path:
        st.markdown(
            '<div class="sf-empty">No image was saved for this event.</div>',
            unsafe_allow_html=True,
        )
        return
    path = resolve_path(image_path)
    if not path.exists():
        st.markdown(
            f'<div class="sf-empty">Image file not found: {esc(image_path)}</div>',
            unsafe_allow_html=True,
        )
        return
    try:
        show_image(bgr_to_rgb(load_image(path)), caption=caption)
    except ImageProcessingError as exc:
        st.warning(f"Could not display image: {exc}")


# ---------------------------------------------------------------------------
# Page: Live Monitoring
# ---------------------------------------------------------------------------
@st.fragment(run_every=0.4)
def live_camera_view() -> None:
    mgr = get_manager()
    if not mgr.is_monitoring():
        st.markdown(
            '<div class="sf-empty">Monitoring is stopped. Click <b>Start Monitoring</b> '
            "to connect the webcam and arm the simulated PIR sensor.</div>",
            unsafe_allow_html=True,
        )
        return
    frame = mgr.get_frame()
    if frame is None:
        error = mgr.camera.status().get("error") if mgr.camera else None
        st.warning(error or "No frame received from the camera.")
        return
    if st.session_state.get("webcam_motion_enabled"):
        result = mgr.check_webcam_motion(frame)
        if result is not None:
            push_result(result, "live_result")
            rerun_app()
    show_image(bgr_to_rgb(frame), caption="Live webcam feed (laptop camera)")


def page_live_monitoring() -> None:
    mgr = get_manager()
    db = get_db()
    monitoring = mgr.is_monitoring()
    page_header(
        "Live Monitoring",
        "View the webcam feed, simulate PIR triggers and capture frames automatically.",
        mode_badge_html()
        + (badge("Monitoring active", "green") if monitoring else badge("Monitoring stopped", "gray")),
    )
    if db.get_bool("simulation_mode", True):
        st.markdown(
            '<div class="sf-mode-banner"><b>SIMULATION MODE</b> &nbsp;|&nbsp; Motion comes from '
            "the simulated PIR sensor, not a physical sensor. Images come from the laptop webcam. "
            "No ESP32 hardware is connected.</div>",
            unsafe_allow_html=True,
        )
    show_flash_message("live_message")

    controls = st.columns(5, gap="small")
    with controls[0]:
        start_clicked = st.button(
            "Start Monitoring", type="primary", key="live_start", width="stretch"
        )
    with controls[1]:
        stop_clicked = st.button("Stop Monitoring", key="live_stop", width="stretch")
    with controls[2]:
        simulate_clicked = st.button(
            "Simulate PIR Motion", key="live_simulate", width="stretch"
        )
    with controls[3]:
        capture_clicked = st.button("Capture Now", key="live_capture", width="stretch")
    with controls[4]:
        no_motion_clicked = st.button(
            "Simulate No Motion", key="live_nomotion", width="stretch"
        )

    if start_clicked:
        ok, message = mgr.start_monitoring()
        flash_message("live_message", message, "success" if ok else "error")
        rerun_app()
    if stop_clicked:
        mgr.stop_monitoring()
        flash_message("live_message", "Monitoring stopped. Camera released.", "info")
        rerun_app()
    if simulate_clicked:
        result = mgr.simulate_motion()
        if result.get("success"):
            push_result(result, "live_result")
        else:
            flash_message("live_message", result.get("error") or "Motion simulation failed.", "error")
        rerun_app()
    if capture_clicked:
        result = mgr.capture_now("Manual Capture")
        if result.get("success"):
            push_result(result, "live_result")
        else:
            flash_message("live_message", result.get("error") or "Capture failed.", "error")
        rerun_app()
    if no_motion_clicked:
        mgr.simulate_no_motion()
        flash_message("live_message", "Simulated PIR motion cleared (no motion).", "info")
        rerun_app()

    st.checkbox(
        "Auto-detect webcam motion with OpenCV background subtraction "
        "(optional; uses the configured cooldown to prevent duplicate events)",
        key="webcam_motion_enabled",
        value=st.session_state.get("webcam_motion_enabled", False),
    )

    camera_status = mgr.camera.status() if mgr.camera is not None else None
    st.markdown(
        '<div class="sf-badge-row" style="margin: 4px 0 10px 0">'
        + (badge("Camera connected", "green") if mgr.camera_connected()
           else badge("Camera disconnected", "gray"))
        + (badge(f"Camera error: {camera_status.get('error')}", "red")
           if camera_status and camera_status.get("error") else "")
        + badge(
            f"Cooldown: {db.get_int('cooldown_seconds', 10)}s "
            f"({mgr.event_manager.decision_engine.cooldown_remaining():.0f}s left)",
            "amber",
        )
        + badge(f"Threshold: {db.get_float('confidence_threshold', 0.45) * 100:.0f}%", "cyan")
        + '</div>',
        unsafe_allow_html=True,
    )

    section_title("Camera Feed")
    if hasattr(st, "fragment"):
        live_camera_view()
    else:  # pragma: no cover - very old Streamlit
        if st.button("Refresh Frame", key="live_refresh"):
            st.rerun()
        if mgr.is_monitoring():
            frame = mgr.get_frame()
            if frame is not None:
                show_image(bgr_to_rgb(frame), caption="Live webcam feed (laptop camera)")

    result = st.session_state.get("live_result")
    if result:
        section_title("Last Detection Result")
        render_result_block(result)


# ---------------------------------------------------------------------------
# Page: AI Detection
# ---------------------------------------------------------------------------
def page_ai_detection() -> None:
    mgr = get_manager()
    db = get_db()
    detector = mgr.event_manager.detector
    use_api = _backend_enabled(db)
    header_badges = (
        badge("Backend API", "cyan")
        if use_api
        else badge(f"Model: {detector.model_name}", "cyan")
        + (badge("Model loaded", "green") if detector.is_loaded else badge("Model not loaded", "pink"))
    )
    page_header(
        "AI Object Detection",
        "Upload an image to test YOLO detection and human / animal classification.",
        header_badges,
    )

    if not use_api and not detector.is_loaded:
        st.error(
            "The AI model is not loaded. "
            + (detector.error or "Model file is missing.")
            + " Run 'python setup_model.py' once with internet access, or use the Settings page."
        )

    section_title("Upload Test Image")
    uploaded = st.file_uploader(
        "Choose an image file (JPG, PNG, BMP or WebP)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="ai_upload",
    )
    if use_api:
        api_url = str(db.get_setting("backend_api_url", "http://localhost:8000"))
        st.markdown(
            f'<div class="sf-sub">Backend API mode is active. Images are sent to '
            f'<span class="sf-mono">{esc(api_url)}/api/detect</span> for inference and storage.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sf-sub">The image is processed locally with the YOLO model. '
            "Each analysis is stored as a Manual Upload event (duplicate events inside the "
            "cooldown period are suppressed).</div>",
            unsafe_allow_html=True,
        )
    button_cols = st.columns([1, 1, 3])
    with button_cols[0]:
        analyze_clicked = st.button(
            "Analyze Image", type="primary", key="ai_analyze",
            disabled=uploaded is None, width="stretch",
        )
    with button_cols[1]:
        clear_clicked = st.button("Clear Result", key="ai_clear", width="stretch")

    if clear_clicked:
        st.session_state.pop("ai_result", None)
        st.session_state.pop("ai_message", None)
        rerun_app()
    if analyze_clicked and uploaded is not None:
        if use_api:
            client = _get_backend_client(db)
            with st.spinner("Sending image to Backend API..."):
                result = client.detect_image_bytes(
                    uploaded.getvalue(),
                    filename=uploaded.name or "upload.jpg",
                    source="Manual Upload (API)",
                    force_save=True,
                    include_image=True,
                )
        else:
            with st.spinner("Running local AI detection..."):
                result = mgr.event_manager.process_image_bytes(
                    uploaded.getvalue(), source="Manual Upload", force_save=True, trigger_alert=True
                )
        if result.get("success"):
            push_result(result, "ai_result")
            flash_message("ai_message", "Analysis complete.", "success")
        else:
            st.session_state.pop("ai_result", None)
            flash_message("ai_message", result.get("error") or "Analysis failed.", "error")
        rerun_app()

    show_flash_message("ai_message")

    result = st.session_state.get("ai_result")
    if result:
        section_title("Detection Result")
        render_result_block(result)
    else:
        st.markdown(
            '<div class="sf-empty">Upload an image and click <b>Analyze Image</b> to see '
            "bounding boxes, confidence scores and the classification result.</div>",
            unsafe_allow_html=True,
        )

    with st.expander("Supported classes and classification notes"):
        st.markdown(
            "- **Humans:** person\n"
            "- **Animals:** dog, cat, cow, sheep, horse, bird, bear, elephant\n"
            "- **Other objects:** bicycle, car, motorcycle, bus, truck, and other COCO classes\n\n"
            "The pretrained YOLOv8n model uses 80 COCO classes. It **cannot identify every "
            "animal species** (for example wild boar or monkey). Custom labels can be added "
            "later with a custom-trained model and `register_animal_class()` in "
            "`detection/classification.py`.\n\n"
            f"Current confidence threshold: **{db.get_float('confidence_threshold', 0.45):.2f}** "
            "(change it on the Settings page)."
        )


# ---------------------------------------------------------------------------
# Page: Detection History
# ---------------------------------------------------------------------------
def page_detection_history() -> None:
    db = get_db()
    page_header(
        "Detection History",
        "Browse, filter and inspect all saved detection events from the local database.",
        mode_badge_html(),
    )
    show_flash_message("history_message")

    category_labels = {
        "All detections": "all",
        "Humans": "human",
        "Animals": "animal",
        "Other objects": "other",
        "Intrusion events only": "intrusion",
    }
    filters = st.columns([1.2, 1.1, 1.1, 1.1], gap="medium")
    with filters[0]:
        category_choice = st.selectbox(
            "Category", list(category_labels.keys()), key="hist_category"
        )
    with filters[1]:
        use_dates = st.checkbox("Filter by date range", key="hist_use_dates")
    with filters[2]:
        date_from = st.date_input(
            "From", value=date.today(), key="hist_date_from", disabled=not use_dates
        )
    with filters[3]:
        date_to = st.date_input(
            "To", value=date.today(), key="hist_date_to", disabled=not use_dates
        )

    date_from_str = date_from.isoformat() if use_dates and date_from else None
    date_to_str = date_to.isoformat() if use_dates and date_to else None
    if date_from_str and date_to_str and date_from_str > date_to_str:
        st.warning("The start date is after the end date. Swap the dates to see results.")
        return

    try:
        events = db.get_events(
            category=category_labels[category_choice],
            date_from=date_from_str,
            date_to=date_to_str,
        )
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")
        return

    head_cols = st.columns([4, 1])
    with head_cols[0]:
        st.markdown(
            f'<div class="sf-sub" style="margin-top:6px">Showing '
            f'<b style="color:#2f8a4e">{len(events)}</b> event(s) from the local SQLite database.</div>',
            unsafe_allow_html=True,
        )
    with head_cols[1]:
        if st.button("Refresh", key="hist_refresh", width="stretch"):
            rerun_app()

    if not events:
        st.markdown(
            '<div class="sf-empty" style="margin-top:12px">No detection events match these '
            "filters. Simulate motion on the Hardware Simulation page or analyze an image on "
            "the AI Detection page.</div>",
            unsafe_allow_html=True,
        )
        return

    for ev in events:
        _render_history_card(ev, db)


def _render_history_card(ev: EventRecord, db: Database) -> None:
    with st.container(border=True):
        cols = st.columns([1.0, 2.2, 0.55], gap="medium")
        with cols[0]:
            path = resolve_path(ev.image_path) if ev.image_path else None
            image_ok = False
            if path is not None and path.exists():
                try:
                    show_image(bgr_to_rgb(load_image(path)))
                    image_ok = True
                except ImageProcessingError as exc:
                    st.warning(f"Invalid image: {exc}")
            if not image_ok:
                reason = "No image saved for this event." if not ev.image_path else (
                    f"Image file is missing: {ev.image_path}"
                )
                st.markdown(
                    f'<div class="sf-empty" style="padding:16px 10px">{esc(reason)}</div>',
                    unsafe_allow_html=True,
                )
        with cols[1]:
            st.markdown(
                '<div class="sf-badge-row" style="margin-bottom:8px">'
                f'{event_type_badge(ev.event_type, ev.detection_status)}'
                f'<span class="sf-mono sf-sub" style="margin:0">Event #{ev.event_id}</span>'
                '</div>'
                + _kv_html("Object", ev.object_class or "-")
                + _kv_html("Confidence", f"{ev.confidence * 100:.0f}%")
                + _kv_html("Number of objects", ev.object_count)
                + _kv_html("Date and time", ev.timestamp)
                + _kv_html("Source", ev.source or "-")
                + _kv_html("Image path", ev.image_path or "-"),
                unsafe_allow_html=True,
            )
            if image_ok:
                with st.expander(f"Inspect captured image (Event #{ev.event_id})"):
                    show_image(bgr_to_rgb(load_image(path)), caption=ev.image_path)
        with cols[2]:
            if st.button("Delete", key=f"delete_event_{ev.event_id}", width="stretch"):
                try:
                    db.delete_event(ev.event_id)
                    flash_message(
                        "history_message",
                        f"Event #{ev.event_id} deleted from the database.",
                        "success",
                    )
                except DatabaseError as exc:
                    flash_message("history_message", f"Delete failed: {exc}", "error")
                rerun_app()


# ---------------------------------------------------------------------------
# Page: Hardware Simulation
# ---------------------------------------------------------------------------
def page_hardware_simulation() -> None:
    mgr = get_manager()
    db = get_db()
    status = mgr.status()
    pir_status = status["pir"]
    camera_status = status["camera"]
    model_status = status["model"]
    sim_mode = db.get_bool("simulation_mode", True)

    page_header(
        "Hardware Simulation",
        "Test motion triggers, webcam capture and image upload without physical hardware.",
        (badge("Simulation mode", "amber") if sim_mode else badge("Hardware mode", "cyan"))
        + (badge("Monitoring active", "green") if status["monitoring"] else badge("Monitoring stopped", "gray")),
    )

    st.markdown(
        '<div class="sf-mode-banner"><b>SIMULATION MODE</b> &nbsp;|&nbsp; '
        "No physical PIR sensor, ESP32-CAM or MicroSD card is connected. "
        "The PIR sensor is simulated in software. Images come from the laptop webcam or a manual upload.</div>",
        unsafe_allow_html=True,
    )
    if not sim_mode:
        st.warning(
            "Simulation Mode is disabled in Settings. ESP32 hardware support is a placeholder "
            "only in this version, so the simulated PIR and laptop webcam are still used for testing."
        )
    show_flash_message("sim_message")

    render_cards([
        card(
            "Simulated PIR Sensor",
            "MONITORING" if pir_status["monitoring"] else "STOPPED",
            f"Simulated by software - motion events: {pir_status['motion_events']}",
            "green" if pir_status["monitoring"] else "amber",
            value_class="green" if pir_status["monitoring"] else "amber",
        ),
        card(
            "Simulated Camera",
            "CONNECTED" if camera_status["connected"] else "DISCONNECTED",
            f"Laptop webcam - device index {camera_status['device_index']}",
            "green" if camera_status["connected"] else "amber",
            value_class="green" if camera_status["connected"] else "amber",
        ),
        card(
            "Monitoring",
            "RUNNING" if status["monitoring"] else "IDLE",
            ("Simulated PIR is armed" if status["monitoring"] else "Start monitoring to arm the PIR"),
            "green" if status["monitoring"] else "cyan",
            value_class="green" if status["monitoring"] else "cyan",
        ),
        card(
            "AI Model",
            "LOADED" if model_status["loaded"] else "NOT LOADED",
            str(model_status["model_name"]),
            "green" if model_status["loaded"] else "pink",
            value_class="green" if model_status["loaded"] else "pink",
        ),
    ])

    # ---------------------------------------------------------- PIR controls
    section_title("PIR Sensor Simulator")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">Start monitoring, then click '
        "<b>Simulate Motion</b> (same as a PIR trigger). The webcam captures an image and the "
        "AI detection pipeline runs on it. Repeated triggers inside the cooldown period are "
        "recorded once.</div>",
        unsafe_allow_html=True,
    )
    row = st.columns(5, gap="small")
    with row[0]:
        start_clicked = st.button(
            "Start Monitoring", type="primary", key="sim_start", width="stretch"
        )
    with row[1]:
        stop_clicked = st.button("Stop Monitoring", key="sim_stop", width="stretch")
    with row[2]:
        motion_clicked = st.button("Simulate Motion", key="sim_motion", width="stretch")
    with row[3]:
        no_motion_clicked = st.button("Simulate No Motion", key="sim_nomotion", width="stretch")
    with row[4]:
        capture_clicked = st.button("Capture Image", key="sim_capture", width="stretch")

    if start_clicked:
        ok, message = mgr.start_monitoring()
        flash_message("sim_message", message, "success" if ok else "error")
        rerun_app()
    if stop_clicked:
        mgr.stop_monitoring()
        flash_message("sim_message", "Monitoring stopped. Camera released.", "info")
        rerun_app()
    if motion_clicked:
        result = mgr.simulate_motion()
        if result.get("success"):
            push_result(result, "sim_result")
        else:
            flash_message("sim_message", result.get("error") or "Motion simulation failed.", "error")
        rerun_app()
    if no_motion_clicked:
        mgr.simulate_no_motion()
        flash_message("sim_message", "Simulated PIR set to no motion.", "info")
        rerun_app()
    if capture_clicked:
        result = mgr.capture_now("Manual Capture (Simulation)")
        if result.get("success"):
            push_result(result, "sim_result")
        else:
            flash_message("sim_message", result.get("error") or "Capture failed.", "error")
        rerun_app()

    # ------------------------------------------------------ camera controls
    section_title("Simulated Camera")
    cam_cols = st.columns([2.4, 1, 1], gap="medium")
    with cam_cols[0]:
        cam_error = camera_status.get("error")
        info = (
            f"<b>{esc(camera_status['name'])}</b><br>"
            f"Device index: {camera_status['device_index']} &nbsp;&middot;&nbsp; "
            f"Status: {'connected' if camera_status['connected'] else 'disconnected'}"
        )
        if cam_error:
            info += f' &nbsp;&middot;&nbsp; <span style="color:#b33a3a">Last error: {esc(str(cam_error))}</span>'
        st.markdown(
            f'<div class="sf-card"><div class="sf-label">Laptop webcam</div>'
            f'<div class="sf-sub" style="margin-top:6px; color:#3c5a49">{info}</div></div>',
            unsafe_allow_html=True,
        )
    with cam_cols[1]:
        if st.button("Connect Camera", key="sim_cam_connect", width="stretch"):
            ok, message = mgr.connect_camera()
            flash_message("sim_message", message, "success" if ok else "error")
            rerun_app()
    with cam_cols[2]:
        if st.button("Disconnect Camera", key="sim_cam_disconnect", width="stretch"):
            mgr.disconnect_camera()
            flash_message("sim_message", "Camera disconnected and released.", "info")
            rerun_app()

    # ------------------------------------------------------ result + upload
    result = st.session_state.get("sim_result")
    if result:
        section_title("Simulation Result")
        render_result_block(result)

    section_title("Manual Image Upload (Camera Test)")
    sim_upload = st.file_uploader(
        "Upload an image to simulate a camera capture",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="sim_upload",
    )
    if st.button(
        "Process Uploaded Image", key="sim_process_upload",
        disabled=sim_upload is None, type="primary",
    ):
        with st.spinner("Running local AI detection..."):
            result = mgr.event_manager.process_image_bytes(
                sim_upload.getvalue(),
                source="Manual Upload (Simulation)",
                force_save=True,
                trigger_alert=True,
            )
        if result.get("success"):
            push_result(result, "sim_result")
            flash_message("sim_message", "Uploaded image processed.", "success")
        else:
            flash_message("sim_message", result.get("error") or "Processing failed.", "error")
        rerun_app()

    # ---------------------------------------- backend-connected ESP32 devices
    if _backend_enabled(db):
        section_title("Connected ESP32-CAM Devices (via Backend API)")
        client = _get_backend_client(db)
        ok, payload = client.list_devices()
        if not ok:
            st.warning(f"Could not fetch devices from backend: {payload}")
        else:
            devices = payload.get("devices") or []
            if not devices:
                st.markdown(
                    '<div class="sf-empty">No ESP32-CAM devices have checked in yet. '
                    'POST heartbeats or JPEGs to <span class="sf-mono">/api/device/upload</span>.</div>',
                    unsafe_allow_html=True,
                )
            else:
                for dev in devices:
                    state_badge = badge("ONLINE", "green") if dev.get("online") else badge("OFFLINE", "gray")
                    st.markdown(
                        '<div class="sf-card accent-cyan">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<b>{esc(str(dev.get("name") or dev.get("device_id")))}</b>{state_badge}</div>'
                        + _kv_html("Device ID", dev.get("device_id", ""))
                        + _kv_html("IP address", dev.get("ip_address") or "-")
                        + _kv_html("Motion / Uploads", f"{dev.get('motion_count', 0)} / {dev.get('upload_count', 0)}")
                        + _kv_html("Last seen", dev.get("last_seen") or "-")
                        + '</div>',
                        unsafe_allow_html=True,
                    )

    # -------------------------------------------------- future hardware info
    section_title("Future Hardware Integration (Placeholder)")
    esp = status["esp32"]
    st.markdown(
        '<div class="sf-card accent-cyan">'
        f'<div class="sf-label">{esc(esp["name"])}</div>'
        '<div style="margin:8px 0">' + badge("Not connected - placeholder", "cyan") + '</div>'
        + _kv_html("Mode", esp["mode"])
        + _kv_html("Planned sensor", "HC-SR501 PIR on ESP32 GPIO")
        + _kv_html("Planned camera", "ESP32-CAM with OV2640 sensor")
        + _kv_html("Module", "hardware/esp32_controller.py")
        + '<div class="sf-sub" style="margin-top:8px">No ESP32 hardware, Wi-Fi or internet is '
        "needed to run the current application. The placeholder interface receives motion events "
        "and captured images over the local network in a future phase.</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: Hardware Setup Guide
# ---------------------------------------------------------------------------
def page_hardware_setup() -> None:
    page_header(
        "Hardware Setup Guide",
        "Simple steps to build and test the ESP32-CAM and PIR sensor setup for SFIDS.",
        badge("Hardware guide", "green") + badge("Placeholder only", "amber"),
    )
    st.markdown(
        '<div class="sf-note warn"><b>Important:</b> The ESP32 hardware controller in this '
        "version is a placeholder only. SFIDS does not yet receive motion events or images from "
        "the ESP32-CAM. Simulation mode and the laptop webcam are the working features. "
        "Use this guide to prepare the hardware for a future update.</div>",
        unsafe_allow_html=True,
    )

    # ----------------------------------------------------------- 1. parts
    section_title("1. Parts You Need")
    st.markdown(
        "| Part | Quantity | Purpose |\n"
        "|---|---|---|\n"
        "| ESP32-CAM (AI Thinker) with OV2640 camera | 1 | Camera and controller board |\n"
        "| ESP32-CAM-MB USB programmer | 1 | Connects the board to a computer for firmware upload |\n"
        "| HC-SR501 PIR motion sensor | 1 | Detects motion near the monitored area |\n"
        "| MicroSD card, 4-32 GB, FAT32 (optional) | 1 | Local image storage on the board |\n"
        "| 5 V power supply, 2 A or more | 1 | Stable power for the ESP32-CAM |\n"
        "| Jumper wires, female to female | 6 or more | Connect the PIR, buzzer and power |\n"
        "| USB data cable | 1 | Connects the ESP32-CAM-MB to the computer |\n"
        "| Active buzzer with transistor or module (optional) | 1 | Local sound at the farm |\n"
        "| Waterproof enclosure (optional) | 1 | Protects the board outdoors |"
    )

    # --------------------------------------------------------- 2. wiring
    section_title("2. Wiring Diagram")
    st.markdown(
        '<div class="sf-wire-box">'
        '<svg viewBox="0 0 760 360" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Wiring diagram: HC-SR501 PIR to ESP32-CAM and optional buzzer">'
        '<rect x="20" y="55" width="200" height="210" rx="16" fill="#f0f8f2" stroke="#9fd3b0" stroke-width="2"/>'
        '<text x="120" y="86" text-anchor="middle" font-size="15" font-weight="700" fill="#22352b">HC-SR501 PIR</text>'
        '<text x="120" y="106" text-anchor="middle" font-size="12" fill="#5e7a68">Motion sensor</text>'
        '<text x="120" y="134" text-anchor="middle" font-size="11" fill="#5e7a68">4.5-20 V input, 3.3 V OUT</text>'
        '<text x="120" y="170" text-anchor="middle" font-size="11" fill="#5e7a68">2 knobs: time and</text>'
        '<text x="120" y="186" text-anchor="middle" font-size="11" fill="#5e7a68">sensitivity</text>'
        '<text x="120" y="228" text-anchor="middle" font-size="11" fill="#5e7a68">Warm-up: 30-60 s</text>'
        '<text x="208" y="130" text-anchor="end" font-size="12" font-weight="700" fill="#b33a3a">VCC</text>'
        '<text x="208" y="185" text-anchor="end" font-size="12" font-weight="700" fill="#33495a">GND</text>'
        '<text x="208" y="240" text-anchor="end" font-size="12" font-weight="700" fill="#2c7a45">OUT</text>'
        '<circle cx="220" cy="125" r="4" fill="#d9534f"/>'
        '<circle cx="220" cy="180" r="4" fill="#5e7a68"/>'
        '<circle cx="220" cy="235" r="4" fill="#3a9b5c"/>'
        '<rect x="480" y="45" width="250" height="280" rx="16" fill="#eef8fc" stroke="#a9d5e3" stroke-width="2"/>'
        '<text x="605" y="80" text-anchor="middle" font-size="15" font-weight="700" fill="#22352b">ESP32-CAM (AI Thinker)</text>'
        '<text x="605" y="100" text-anchor="middle" font-size="12" fill="#5e7a68">Camera and controller board</text>'
        '<text x="605" y="122" text-anchor="middle" font-size="11" fill="#5e7a68">Camera pins are fixed. Do not reassign them.</text>'
        '<text x="492" y="130" font-size="12" font-weight="700" fill="#b33a3a">5V</text>'
        '<text x="492" y="185" font-size="12" font-weight="700" fill="#33495a">GND</text>'
        '<text x="492" y="240" font-size="12" font-weight="700" fill="#2c7a45">GPIO13</text>'
        '<text x="492" y="300" font-size="12" font-weight="700" fill="#9c6b12">GPIO14</text>'
        '<circle cx="480" cy="125" r="4" fill="#d9534f"/>'
        '<circle cx="480" cy="180" r="4" fill="#5e7a68"/>'
        '<circle cx="480" cy="235" r="4" fill="#3a9b5c"/>'
        '<circle cx="480" cy="295" r="4" fill="#c98a1b"/>'
        '<path d="M220 125 H480" stroke="#d9534f" stroke-width="3" fill="none"/>'
        '<path d="M220 180 H480" stroke="#5e7a68" stroke-width="3" fill="none"/>'
        '<path d="M220 235 H480" stroke="#3a9b5c" stroke-width="3" fill="none"/>'
        '<rect x="285" y="108" width="130" height="18" rx="6" fill="#ffffff"/>'
        '<text x="350" y="121" text-anchor="middle" font-size="11" font-weight="700" fill="#b33a3a">5 V power</text>'
        '<rect x="285" y="163" width="130" height="18" rx="6" fill="#ffffff"/>'
        '<text x="350" y="176" text-anchor="middle" font-size="11" font-weight="700" fill="#33495a">GND (common)</text>'
        '<rect x="278" y="218" width="144" height="18" rx="6" fill="#ffffff"/>'
        '<text x="350" y="231" text-anchor="middle" font-size="11" font-weight="700" fill="#2c7a45">GPIO13 (PIR signal)</text>'
        '<rect x="20" y="300" width="230" height="42" rx="12" fill="#fff9e6" stroke="#f0d48f" stroke-width="2"/>'
        '<text x="135" y="326" text-anchor="middle" font-size="12" font-weight="700" fill="#7a5a13">Active buzzer (optional)</text>'
        '<path d="M480 295 H390 V321 H250" stroke="#c98a1b" stroke-width="3" stroke-dasharray="7 5" fill="none"/>'
        '<text x="386" y="286" text-anchor="middle" font-size="11" font-weight="700" fill="#9c6b12">Optional: GPIO14 via transistor or buzzer module</text>'
        '<rect x="480" y="300" width="250" height="42" rx="12" fill="#fff9e6" stroke="#f0d48f" stroke-width="2"/>'
        '<text x="605" y="317" text-anchor="middle" font-size="11" font-weight="700" fill="#7a5a13">Power: 5 V supply, 2 A or more</text>'
        '<text x="605" y="333" text-anchor="middle" font-size="11" fill="#7a5a13">Do not power the board from the 3.3 V pin</text>'
        '</svg></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:10px">'
        '<span style="color:#b33a3a;font-weight:700">Red = 5 V power</span> &nbsp;|&nbsp; '
        '<span style="color:#33495a;font-weight:700">Black = GND</span> &nbsp;|&nbsp; '
        '<span style="color:#2c7a45;font-weight:700">Green = PIR signal</span> &nbsp;|&nbsp; '
        '<span style="color:#9c6b12;font-weight:700">Dashed amber = optional buzzer</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "| From | To ESP32-CAM | Wire color (example) | Notes |\n"
        "|---|---|---|---|\n"
        "| HC-SR501 VCC | 5V | Red | Use 5 V from the supply. The PIR accepts 4.5-20 V. |\n"
        "| HC-SR501 GND | GND | Black | Common ground for all parts. |\n"
        "| HC-SR501 OUT | GPIO13 | Green | Motion signal. PIR OUT is 3.3 V logic and is safe for the ESP32. |\n"
        "| Buzzer module IN (optional) | GPIO14 | Amber | Use a buzzer module or an NPN transistor. Never drive a bare buzzer directly from a GPIO pin. |\n"
        "| Buzzer module VCC and GND (optional) | 5V and GND | Red and black | Use the same 5 V supply and a common ground. |"
    )

    # ------------------------------------------------------ 3. precautions
    section_title("3. Power and GPIO Precautions")
    st.markdown(
        '<div class="sf-card accent-amber">'
        '<div class="sf-guide-list" style="margin-top:0">'
        "<ul>"
        "<li>Power the ESP32-CAM from its <b>5V</b> and <b>GND</b> pins with a 5 V supply that can "
        "give at least <b>2 A</b>. The 3.3V pin is not a power input for the board.</li>"
        "<li>Do not use the external 5 V supply and the USB programmer at the same time. "
        "Unplug the programmer before you connect the external supply.</li>"
        "<li>Connect all grounds together: ESP32-CAM GND, HC-SR501 GND and buzzer supply GND.</li>"
        "<li>Wi-Fi and camera start-up draw short high-current peaks. A weak supply or long thin "
        "wires can cause brownout resets (the board restarts again and again).</li>"
        "<li>The HC-SR501 needs about <b>30-60 seconds</b> to warm up after power on. It can "
        "trigger without motion during warm-up.</li>"
        "<li>GPIO13 is used for the PIR signal. A MicroSD card in 4-bit mode also uses GPIO13. "
        "Use SD 1-bit mode in the firmware, or do not use the SD card together with the PIR.</li>"
        "<li>Do not use these pins for the PIR or buzzer: GPIO0 (boot and camera clock), "
        "GPIO16 (PSRAM), GPIO4 (flash LED), GPIO12 and GPIO15 (boot straps), GPIO1 and GPIO3 "
        "(USB serial). The camera uses internal pins; do not reassign them.</li>"
        "<li>The PIR has two small knobs. <b>Time</b> sets how long OUT stays high after motion. "
        "<b>Sensitivity</b> sets the detection range. Turn them with a small screwdriver.</li>"
        "<li>The optional buzzer is for local sound at the farm. The SFIDS alert sound on the "
        "laptop is separate and works without this buzzer.</li>"
        "</ul></div></div>",
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------- 4. software
    section_title("4. Software Setup (Arduino IDE)")
    st.markdown(
        "1. Install **Arduino IDE 2.x** from `arduino.cc`."
    )
    st.markdown(
        "2. Add the ESP32 board package: **File > Preferences > Additional boards manager URLs** "
        "and add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`. "
        "Then open **Tools > Board > Boards Manager**, search for `esp32` by Espressif "
        "Systems and install it."
    )
    st.markdown(
        "3. Select the board: **Tools > Board > ESP32 Arduino > AI Thinker ESP32-CAM**."
    )
    st.markdown(
        "4. Plug the ESP32-CAM into the **ESP32-CAM-MB** programmer. Connect the programmer "
        "to the computer with a USB **data** cable. Select the new COM port in **Tools > Port**."
    )
    st.markdown(
        "5. Set **Tools > Upload Speed** to `115200`. Use `921600` only if your cable is reliable."
    )
    st.markdown(
        "6. Put the board in upload mode: press and hold the **IO0** button on the programmer, "
        "press and release **RST**, then release **IO0**. If your board has no buttons, "
        "connect GPIO0 to GND with a jumper wire."
    )
    st.markdown(
        "7. Open the firmware sketch and click **Upload**. Wait for the message "
        "`Done uploading`."
    )
    st.markdown(
        "8. Press **RST** once to run the firmware. Remove the GPIO0 to GND jumper wire "
        "if you added one."
    )
    st.markdown(
        "9. Open the **Serial Monitor** at `115200` baud to see messages and the board IP address."
    )
    st.markdown(
        "10. Test the PIR first with the small sketch below. Then flash the camera firmware, "
        "for example the **CameraWebServer** example (board: AI Thinker ESP32-CAM, with your "
        "Wi-Fi name and password)."
    )
    st.markdown(
        '<div class="sf-label" style="margin-top:6px">PIR test sketch (GPIO13)</div>',
        unsafe_allow_html=True,
    )
    st.code(
        "const int PIR_PIN = 13;  // HC-SR501 OUT -> GPIO13\n\n"
        "void setup() {\n"
        "  Serial.begin(115200);\n"
        "  pinMode(PIR_PIN, INPUT);\n"
        "  Serial.println(\"PIR test started. Wait 60 s for warm-up.\");\n"
        "}\n\n"
        "void loop() {\n"
        "  if (digitalRead(PIR_PIN) == HIGH) {\n"
        "    Serial.println(\"Motion detected!\");\n"
        "    delay(1000);  // avoid many prints for one event\n"
        "  }\n"
        "}",
        language="cpp",
    )

    # --------------------------------------------------- 5. test hardware
    section_title("5. Test the PIR and Camera")
    st.markdown(
        '<div class="sf-card accent-green">'
        '<div class="sf-label">PIR sensor test</div>'
        '<ul class="sf-guide-list">'
        "<li>Power the board and wait 60 seconds for the PIR warm-up.</li>"
        "<li>Open Serial Monitor at 115200 baud.</li>"
        "<li>Move your hand in front of the PIR dome. The small LED on the PIR module "
        "lights up, and Serial Monitor shows <b>Motion detected!</b></li>"
        "<li>If there is no trigger, turn the sensitivity knob clockwise a little and test again.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sf-card accent-cyan">'
        '<div class="sf-label">Camera test</div>'
        '<ul class="sf-guide-list">'
        "<li>Flash the camera firmware and open Serial Monitor at 115200 baud.</li>"
        "<li>Write down the IP address shown in Serial Monitor, for example "
        "`192.168.1.50`. The board and the laptop must use the same Wi-Fi network.</li>"
        "<li>Open `http://&lt;esp32-ip&gt;/` in a web browser. For the standard "
        "CameraWebServer example, the live stream is at `http://&lt;esp32-ip&gt;:81/stream`.</li>"
        "<li>If the image is dark, check the camera ribbon cable. If the image is missing, "
        "check that the board is set to <b>AI Thinker ESP32-CAM</b>.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )

    # ----------------------------------------------- 6. connect to SFIDS
    section_title("6. Connect the ESP32 to the SFIDS App")
    st.markdown(
        '<div class="sf-note"><b>Not functional yet:</b> The current SFIDS version does not '
        "receive motion events or images from the ESP32-CAM. The file "
        "<span class=\"sf-mono\">hardware/esp32_controller.py</span> contains placeholder "
        "classes only. Real hardware mode does not work in this version.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "**Working setup in this version (Keep Simulation Mode ON):**\n"
        "1. Open **Settings** and keep **Simulation Mode** selected. Click **Save Settings**.\n"
        "2. Open **Live Monitoring** or **Hardware Simulation** and click **Start Monitoring**.\n"
        "3. Click **Simulate PIR Motion**. The app captures a frame from the laptop webcam "
        "and runs the same AI detection, database and alert steps.\n"
        "4. For a test without a webcam, upload an image on **AI Detection** or "
        "**Hardware Simulation**."
    )
    st.markdown(
        "**Future connection plan (not implemented):** The firmware will send each JPEG capture "
        "to the laptop over local Wi-Fi after a PIR trigger. The app will pass that image through "
        "the same YOLO detection pipeline. No cloud service is needed."
    )
    st.markdown(
        "**How to change the mode setting in the app:**\n"
        "1. Open **Settings**.\n"
        "2. In **Detection and Capture**, clear the **Simulation Mode** checkbox.\n"
        "3. Click **Save Settings**.\n"
        "4. The sidebar badge changes to **HARDWARE**, and the banner shows "
        "**Hardware mode (placeholder)**.\n"
        "5. In this version, the simulated PIR and laptop webcam are still used when the mode "
        "is off. The app shows a warning that ESP32 hardware support is a placeholder only. "
        "Select **Simulation Mode** again to remove the warning."
    )

    # ------------------------------------------------------- 7. troubleshooting
    section_title("7. Troubleshooting")
    st.markdown(
        "| Problem | What to check |\n"
        "|---|---|\n"
        "| Board not found by the computer | Use a USB **data** cable, not a charge-only cable. "
        "Install the USB-to-serial driver for the programmer (for example CH340 or CP2102). "
        "Try another USB port. |\n"
        "| Upload fails or stops at `Connecting...` | Put the board in upload mode again: hold IO0, "
        "press RST, release IO0. Lower the upload speed to 115200. Check the selected COM port. |\n"
        "| PIR triggers all the time | Wait 60 seconds after power on. Turn the sensitivity knob "
        "counter-clockwise a little. Keep the sensor away from heat, sunlight and moving curtains. |\n"
        "| PIR never triggers | Check the VCC, GND and OUT wires. Turn the sensitivity knob clockwise. "
        "Check that OUT goes to GPIO13 and the sketch reads GPIO13. |\n"
        "| Board restarts again and again | Use a 5 V supply rated 2 A or more. Use short, thick wires. "
        "Unplug the USB programmer when the external supply is connected. |\n"
        "| Camera image is missing or dark | Check the camera ribbon cable and connector. "
        "Select the AI Thinker ESP32-CAM board. Do not reassign camera pins. |\n"
        "| No text in Serial Monitor | Set the baud rate to **115200**. Press RST after opening the "
        "Serial Monitor. Check the correct COM port. |\n"
        "| MicroSD card does not work with the PIR | The SD card in 4-bit mode uses GPIO13. Use SD "
        "1-bit mode in the firmware, or remove the SD card. |\n"
        "| No sound from the buzzer | Use an active buzzer module or a transistor driver. Check the "
        "module VCC and GND. Do not connect a bare buzzer directly to a GPIO pin. |"
    )
    st.markdown(
        '<div class="sf-sub" style="margin-top:8px">Wiring references: AI Thinker ESP32-CAM '
        "pinout (Random Nerd Tutorials), ESP32-CAM with PIR sensor guide (SolderHub), "
        "motion-activated ESP32-CAM guide (MakerGuides). Check your own board version before "
        "you connect power.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: Settings
# ---------------------------------------------------------------------------
def page_settings() -> None:
    db = get_db()
    mgr = get_manager()
    settings = db.get_all_settings()
    page_header(
        "Settings",
        "Configure detection, capture, storage and alert behaviour. Settings are saved in SQLite.",
        mode_badge_html(),
    )
    show_flash_message("settings_message")

    schema = {
        "confidence_threshold": ("AI Confidence Threshold", float, 0.05, 0.95, 0.05,
                                 "Minimum confidence for a detected object to be counted."),
        "cooldown_seconds": ("Motion Detection Cooldown (seconds)", int, 0, 3600, 1,
                             "Minimum time between two recorded intrusion events."),
        "camera_index": ("Camera Device Index", int, 0, 10, 1,
                         "OpenCV webcam index. 0 is usually the built-in camera."),
    }

    section_title("Detection and Capture")
    with st.form("settings_form"):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            try:
                conf_val = float(settings.get("confidence_threshold", 0.45))
            except (TypeError, ValueError):
                conf_val = 0.45
            conf_val = max(0.05, min(0.95, conf_val))
            confidence = st.slider(
                "AI Confidence Threshold",
                min_value=0.05, max_value=0.95, step=0.05, value=conf_val,
                help="Minimum confidence for a detected object to be counted.",
            )
            try:
                cooldown_val = int(float(settings.get("cooldown_seconds", 10)))
            except (TypeError, ValueError):
                cooldown_val = 10
            cooldown = st.number_input(
                "Motion Detection Cooldown (seconds)",
                min_value=0, max_value=3600, step=1, value=max(0, min(3600, cooldown_val)),
                help="Minimum time between two recorded intrusion events.",
            )
            try:
                cam_val = int(float(settings.get("camera_index", 0)))
            except (TypeError, ValueError):
                cam_val = 0
            camera_index = st.number_input(
                "Camera Device Index",
                min_value=0, max_value=10, step=1, value=max(0, min(10, cam_val)),
                help="OpenCV webcam index. 0 is usually the built-in camera.",
            )
            image_dir = st.text_input(
                "Image Storage Directory",
                value=str(settings.get("image_storage_dir", "captured_images")),
                help="Folder for captured images. Relative to the project root.",
            )
        with col2:
            auto_capture = st.checkbox(
                "Automatic Image Capture",
                value=str(settings.get("auto_capture", "true")).lower() in ("1", "true", "yes", "on"),
                help="Save an image automatically when motion is simulated.",
            )
            simulation_mode = st.checkbox(
                "Simulation Mode",
                value=str(settings.get("simulation_mode", "true")).lower() in ("1", "true", "yes", "on"),
                help="Use the simulated PIR and laptop webcam instead of ESP32 hardware.",
            )
            st.markdown(
                '<div class="sf-sub" style="margin-top:8px">Model path: '
                f'<span class="sf-mono">{esc(str(settings.get("model_path", "")))}</span><br>'
                "Alerts are local only (screen alert and optional sound). "
                "Change the alert sound in the Alert Sound Settings section below.</div>",
                unsafe_allow_html=True,
            )
        submitted = st.form_submit_button("Save Settings", type="primary")

    if submitted:
        image_dir_clean = image_dir.strip() or "captured_images"
        try:
            target_dir = resolve_path(image_dir_clean)
            target_dir.mkdir(parents=True, exist_ok=True)
            if not target_dir.is_dir():
                raise OSError("path is not a directory")
        except OSError as exc:
            flash_message("settings_message", f"Invalid image storage directory: {exc}", "error")
            rerun_app()
        try:
            db.set_setting("confidence_threshold", f"{float(confidence):.2f}")
            db.set_setting("cooldown_seconds", int(cooldown))
            db.set_setting("camera_index", int(camera_index))
            db.set_setting("image_storage_dir", image_dir_clean.replace("\\", "/"))
            db.set_setting("auto_capture", str(bool(auto_capture)).lower())
            db.set_setting("simulation_mode", str(bool(simulation_mode)).lower())
            mgr.event_manager.decision_engine.set_cooldown(float(cooldown))
            # Reconnect the camera if the device index changed while connected.
            if mgr.camera is not None and mgr.camera.device_index != int(camera_index):
                was_monitoring = mgr.is_monitoring()
                mgr.stop_monitoring()
                if was_monitoring:
                    mgr.start_monitoring()
            flash_message("settings_message", "Settings saved successfully.", "success")
        except DatabaseError as exc:
            flash_message("settings_message", f"Could not save settings: {exc}", "error")
        rerun_app()

    if st.button("Reset to Default Settings", key="settings_reset"):
        try:
            for name, value in DEFAULT_SETTINGS.items():
                db.set_setting(name, value)
            for widget_key in (
                "alert_sound_choice", "alert_volume_slider",
                "alert_sound_enabled", "alert_sound_muted",
            ):
                st.session_state.pop(widget_key, None)
            mgr.event_manager.decision_engine.set_cooldown(
                float(DEFAULT_SETTINGS["cooldown_seconds"])
            )
            flash_message("settings_message", "Settings reset to default values.", "success")
        except DatabaseError as exc:
            flash_message("settings_message", f"Reset failed: {exc}", "error")
        rerun_app()

    # ------------------------------------------------------------- AI model
    section_title("AI Model")
    detector = mgr.event_manager.detector
    model_status = detector.status()
    st.markdown(
        '<div class="sf-card accent-green">'
        + _kv_html("Model file", model_status["model_path"])
        + _kv_html("Model exists on disk", "Yes" if model_status["model_exists"] else "No")
        + _kv_html("Model loaded", "Yes" if model_status["loaded"] else "No")
        + _kv_html("Confidence threshold", f"{model_status['confidence_threshold']:.2f}")
        + (_kv_html("Last error", model_status["error"]) if model_status["error"] else "")
        + '<div class="sf-sub" style="margin-top:8px">The model is downloaded once and stored '
        "locally in models/. After setup, inference works without internet.</div></div>",
        unsafe_allow_html=True,
    )
    model_cols = st.columns([1.3, 1.3, 3])
    with model_cols[0]:
        if st.button("Download / Load Model", key="settings_download_model", width="stretch"):
            with st.spinner("Checking model file (download needs internet once)..."):
                try:
                    target = ensure_model(db.get_model_path(), download=True)
                    clear_detector_cache()
                    new_detector = get_detector(
                        target, db.get_float("confidence_threshold", 0.45)
                    )
                    new_detector.load()
                    mgr.event_manager.detector = new_detector
                    if new_detector.is_loaded:
                        flash_message(
                            "settings_message",
                            f"AI model ready: {new_detector.model_name}", "success",
                        )
                    else:
                        flash_message(
                            "settings_message",
                            f"Model found but could not load: {new_detector.error}", "error",
                        )
                except Exception as exc:
                    flash_message("settings_message", f"Model setup failed: {exc}", "error")
            rerun_app()
    with model_cols[1]:
        if st.button("Reload Model", key="settings_reload_model", width="stretch"):
            if detector.load():
                flash_message("settings_message", "Model reloaded from local file.", "success")
            else:
                flash_message(
                    "settings_message",
                    f"Model could not load: {detector.error or 'unknown error'}", "error",
                )
            rerun_app()

    # ------------------------------------------------------- alert sounds
    section_title("Alert Sound Settings")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">Choose a pleasant sound for '
        "human and animal alerts. Alerts play only for living beings (people and animals). "
        "Vehicles and other objects never play a sound. Sound files are stored locally in "
        '<span class="sf-mono">assets/sounds/</span>. No internet is used.</div>',
        unsafe_allow_html=True,
    )
    sound_name = resolve_sound_name(settings.get("alert_sound_name", DEFAULT_ALERT_SOUND))
    sound_keys = list(ALERT_SOUNDS.keys())
    try:
        volume_value = int(float(settings.get("alert_volume", 70)))
    except (TypeError, ValueError):
        volume_value = 70
    sound_cols = st.columns([1.25, 1], gap="large")
    with sound_cols[0]:
        selected_sound = st.radio(
            "Alert sound",
            sound_keys,
            index=sound_keys.index(sound_name) if sound_name in sound_keys else 0,
            format_func=lambda key: ALERT_SOUNDS[key]["label"],
            key="alert_sound_choice",
        )
        st.markdown(
            f'<div class="sf-sub">{esc(ALERT_SOUNDS[selected_sound]["description"])}</div>',
            unsafe_allow_html=True,
        )
    with sound_cols[1]:
        alert_volume = st.slider(
            "Alert volume",
            min_value=0, max_value=100, step=5,
            value=max(0, min(100, volume_value)),
            key="alert_volume_slider",
        )
        sound_enabled = st.checkbox(
            "Alert sound on intrusion",
            value=str(settings.get("alert_sound", "true")).lower() in ("1", "true", "yes", "on"),
            help="Play the selected sound when a human or animal is detected.",
            key="alert_sound_enabled",
        )
        alert_muted = st.checkbox(
            "Mute alert sounds",
            value=str(settings.get("alert_muted", "false")).lower() in ("1", "true", "yes", "on"),
            help="Stop all alert sounds. On-screen alerts still show.",
            key="alert_sound_muted",
        )
    st.markdown(
        '<div class="sf-label" style="margin-top:4px">Preview sounds</div>',
        unsafe_allow_html=True,
    )
    for key in sound_keys:
        info = ALERT_SOUNDS[key]
        pv_cols = st.columns([4, 1.2, 1.1], gap="small")
        with pv_cols[0]:
            active = badge("Selected", "green") if key == selected_sound else ""
            st.markdown(
                f'<div style="padding:4px 0"><b>{esc(info["label"])}</b> {active}'
                f'<div class="sf-sub">{esc(info["description"])}</div></div>',
                unsafe_allow_html=True,
            )
        with pv_cols[1]:
            if st.button("Play Preview", key=f"preview_sound_{key}", width="stretch"):
                if int(alert_volume) <= 0:
                    flash_message(
                        "settings_message",
                        "Volume is 0. Increase the volume to hear the preview.",
                        "warning",
                    )
                elif mgr.event_manager.alert_system.preview_sound(key, alert_volume):
                    flash_message(
                        "settings_message",
                        f"Preview playing: {info['label']}.", "success",
                    )
                else:
                    flash_message(
                        "settings_message",
                        "Sound playback is not available on this system. "
                        "On-screen alerts still work.",
                        "warning",
                    )
                rerun_app()
        with pv_cols[2]:
            st.markdown(
                f'<div class="sf-sub" style="padding-top:10px">{esc(info["filename"])}</div>',
                unsafe_allow_html=True,
            )
    if st.button("Save Alert Sound Settings", key="save_sound_settings", type="primary"):
        try:
            db.set_setting("alert_sound_name", selected_sound)
            db.set_setting("alert_volume", int(alert_volume))
            db.set_setting("alert_sound", str(bool(sound_enabled)).lower())
            db.set_setting("alert_muted", str(bool(alert_muted)).lower())
            flash_message(
                "settings_message",
                f"Alert sound saved: {ALERT_SOUNDS[selected_sound]['label']}, "
                f"volume {int(alert_volume)}%"
                + (", muted" if alert_muted else "") + ".",
                "success",
            )
        except DatabaseError as exc:
            flash_message("settings_message", f"Could not save alert sound: {exc}", "error")
        rerun_app()

    # -------------------------------------------------- backend API service
    section_title("Backend API Service (Optional)")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">By default, SFIDS runs fully offline '
        'in this process. Enable Backend API mode to route AI Detection uploads through '
        '<span class="sf-mono">run_backend.py</span> (or a free Cloudflare Tunnel / hosted instance) '
        'and view registered ESP32-CAM devices.</div>',
        unsafe_allow_html=True,
    )
    use_api_default = _backend_enabled(db)
    api_url_default = str(db.get_setting("backend_api_url", "http://localhost:8000") or "http://localhost:8000")
    api_key_default = str(db.get_setting("backend_api_key", "") or "")
    with st.form("backend_api_form"):
        use_api_input = st.checkbox(
            "Use Backend API for AI Detection",
            value=use_api_default,
            help="When off, images are processed directly in this Streamlit process.",
        )
        b_col1, b_col2 = st.columns([1.6, 1], gap="large")
        with b_col1:
            api_url_input = st.text_input(
                "Backend API URL",
                value=api_url_default,
                help="Example: http://localhost:8000 or https://your-tunnel.trycloudflare.com",
            )
        with b_col2:
            api_key_input = st.text_input(
                "API Key (optional)",
                value=api_key_default,
                type="password",
                help="Must match SFIDS_API_KEY on the backend server (leave blank if auth is disabled).",
            )
        save_api = st.form_submit_button("Save Backend Settings", type="primary")
    if save_api:
        try:
            db.set_setting("use_backend_api", str(bool(use_api_input)).lower())
            db.set_setting("backend_api_url", api_url_input.strip().rstrip("/") or "http://localhost:8000")
            db.set_setting("backend_api_key", api_key_input.strip())
            flash_message("settings_message", "Backend API settings saved.", "success")
        except DatabaseError as exc:
            flash_message("settings_message", f"Could not save backend settings: {exc}", "error")
        rerun_app()

    if st.button("Test Backend Connection", key="settings_test_backend"):
        client = BackendClient(
            base_url=api_url_default,
            api_key=api_key_default,
        )
        ok, data = client.health()
        if not ok:
            st.error(str(data))
        else:
            st.success(
                f"Connected to {data.get('service', 'SFIDS Backend')} v{data.get('version', '?')} — "
                f"DB OK: {data.get('db_ok')}, Model loaded: {data.get('model_loaded')}, "
                f"Auth enabled: {data.get('auth_enabled')}"
            )

    # ------------------------------------------------------------- database
    section_title("Local Database")
    try:
        stats = db.get_stats()
        total_records = stats["total_events"]
    except DatabaseError:
        total_records = 0
    st.markdown(
        '<div class="sf-card accent-cyan">'
        + _kv_html("Database file", str(db.db_path))
        + _kv_html("Stored detection records", total_records)
        + _kv_html("Captured images folder", str(db.get_image_dir()))
        + '</div>',
        unsafe_allow_html=True,
    )
    confirm_clear = st.checkbox(
        "I understand that clearing history deletes all detection records (image files stay on disk)",
        key="settings_confirm_clear",
    )
    if st.button(
        "Clear Detection History", key="settings_clear_history", disabled=not confirm_clear
    ):
        try:
            removed = db.clear_events()
            mgr.event_manager.decision_engine.reset_cooldown()
            flash_message(
                "settings_message",
                f"Deleted {removed} detection record(s). Image files were kept.",
                "success",
            )
        except DatabaseError as exc:
            flash_message("settings_message", f"Clear failed: {exc}", "error")
        rerun_app()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_directories()
    get_db()
    page = render_sidebar()
    render_global_alert()
    if page == "Dashboard":
        page_dashboard()
    elif page == "Live Monitoring":
        page_live_monitoring()
    elif page == "AI Detection":
        page_ai_detection()
    elif page == "Detection History":
        page_detection_history()
    elif page == "Hardware Simulation":
        page_hardware_simulation()
    elif page == "Hardware Setup Guide":
        page_hardware_setup()
    elif page == "Settings":
        page_settings()


if __name__ == "__main__":
    main()
