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

from core.event_manager import EventManager
from database.db import Database, DatabaseError, EventRecord
from detection.classification import CATEGORY_COLORS_HEX
from detection.image_processing import ImageProcessingError, bgr_to_rgb, load_image
from detection.object_detection import clear_detector_cache, ensure_model, get_detector
from simulation.simulation_manager import SimulationManager
from utils.config import (
    BASE_DIR,
    DEFAULT_SETTINGS,
    ensure_directories,
    resolve_path,
)

PAGES = [
    "Dashboard",
    "Live Monitoring",
    "AI Detection",
    "Detection History",
    "Hardware Simulation",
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
# Styling (dark Monokai-inspired, green accents, system fonts only)
# ---------------------------------------------------------------------------
CSS = """
:root {
  --bg: #1e1f1c; --panel: #272822; --panel2: #2f3129; --border: #3e3d32;
  --text: #f8f8f2; --muted: #a6a28c; --green: #a6e22e; --pink: #f92672;
  --cyan: #66d9ef; --amber: #fd971f; --purple: #ae81ff;
}
html, body, [class*="css"] { font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 15% -10%, rgba(166,226,46,0.07), transparent 60%), #1e1f1c; color: #f8f8f2; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding: 1.2rem 2rem 3rem 2rem; max-width: 1480px; }
h1, h2, h3, h4, h5 { color: #f8f8f2 !important; letter-spacing: -0.01em; }

/* Sidebar */
[data-testid="stSidebar"] { background: #171814; border-right: 1px solid #3e3d32; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  display: flex; align-items: center; width: 100%; padding: 8px 12px; margin: 0;
  border-radius: 9px; border: 1px solid transparent; cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #272822; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(166,226,46,0.12); border-color: rgba(166,226,46,0.45);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #a6e22e !important; font-weight: 700; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 0.93rem; color: #d9d7c7; }
[data-testid="stSidebar"] [role="radiogroup"] input { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] div[data-testid="stMarkdownContainer"] { width: 100%; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  background: #272822; color: #a6e22e; border: 1px solid #4a4b3f; border-radius: 9px;
  font-weight: 600; padding: 0.45rem 0.9rem; transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #a6e22e; background: #2f3129; color: #c8f565;
}
.stButton > button:disabled { opacity: 0.45; color: #8a8775; border-color: #3e3d32; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: #a6e22e; color: #171814; border-color: #a6e22e; font-weight: 700;
}
.stButton > button[kind="primary"]:hover { background: #b9ef4a; color: #171814; }

/* Inputs */
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
  background: #272822 !important; color: #f8f8f2 !important; border-color: #3e3d32 !important;
}
.stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div {
  background: #272822 !important; border-color: #3e3d32 !important; color: #f8f8f2 !important;
}
[data-testid="stFileUploader"] section {
  background: #272822; border: 1px dashed #4a4b3f; border-radius: 10px; padding: 1rem;
}
[data-testid="stFileUploader"] section:hover { border-color: #a6e22e; }
[data-testid="stExpander"] { background: #272822; border: 1px solid #3e3d32; border-radius: 10px; }
[data-testid="stExpander"] summary { color: #a6e22e; font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #3e3d32 !important; border-radius: 12px !important; background: rgba(39,40,34,0.55); }
[data-testid="stAlert"] { border-radius: 10px; }
hr { border-color: #3e3d32; }

/* Custom components */
.sf-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
.sf-logo { width: 38px; height: 38px; border-radius: 10px; background: rgba(166,226,46,0.14);
  border: 1px solid rgba(166,226,46,0.45); display: flex; align-items: center; justify-content: center; font-size: 1.2rem; }
.sf-brand-title { font-size: 1.22rem; font-weight: 800; color: #f8f8f2; letter-spacing: 0.02em; line-height: 1.1; }
.sf-brand-sub { font-size: 0.72rem; color: #a6a28c; letter-spacing: 0.04em; text-transform: uppercase; }
.sf-header { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  padding-bottom: 14px; margin-bottom: 16px; border-bottom: 1px solid #3e3d32; }
.sf-title { font-size: 1.85rem; font-weight: 800; margin: 0; line-height: 1.15; color: #f8f8f2; }
.sf-subtitle { color: #a6a28c; margin-top: 4px; font-size: 0.93rem; }
.sf-badge-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.sf-badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.68rem;
  font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; border: 1px solid; white-space: nowrap; }
.sf-badge.green { color: #a6e22e; border-color: rgba(166,226,46,0.55); background: rgba(166,226,46,0.10); }
.sf-badge.pink { color: #ff5c93; border-color: rgba(249,38,114,0.6); background: rgba(249,38,114,0.12); }
.sf-badge.cyan { color: #7fe3f5; border-color: rgba(102,217,239,0.55); background: rgba(102,217,239,0.10); }
.sf-badge.amber { color: #fd971f; border-color: rgba(253,151,31,0.6); background: rgba(253,151,31,0.10); }
.sf-badge.red { color: #ff6b6b; border-color: rgba(255,107,107,0.6); background: rgba(255,107,107,0.10); }
.sf-badge.gray { color: #b5b29e; border-color: #4a4b3f; background: rgba(255,255,255,0.03); }
.sf-card { background: #272822; border: 1px solid #3e3d32; border-radius: 12px; padding: 15px 17px;
  margin-bottom: 12px; box-shadow: 0 4px 14px rgba(0,0,0,0.22); }
.sf-card.accent-green { border-top: 3px solid #a6e22e; }
.sf-card.accent-pink { border-top: 3px solid #f92672; }
.sf-card.accent-cyan { border-top: 3px solid #66d9ef; }
.sf-card.accent-amber { border-top: 3px solid #fd971f; }
.sf-card.accent-purple { border-top: 3px solid #ae81ff; }
.sf-label { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.09em; color: #a6a28c; font-weight: 700; }
.sf-value { font-size: 2.05rem; font-weight: 800; line-height: 1.1; margin-top: 7px; color: #f8f8f2;
  font-family: Consolas, "Courier New", monospace; }
.sf-value.green { color: #a6e22e; } .sf-value.pink { color: #ff5c93; }
.sf-value.cyan { color: #66d9ef; } .sf-value.amber { color: #fd971f; }
.sf-value.small { font-size: 1.28rem; }
.sf-value.white { color: #f8f8f2; }
.sf-sub { font-size: 0.82rem; color: #a6a28c; margin-top: 5px; line-height: 1.4; }
.sf-section-title { font-size: 1.02rem; font-weight: 700; margin: 20px 0 8px 0; color: #f8f8f2;
  display: flex; align-items: center; gap: 8px; }
.sf-section-title::before { content: ""; width: 4px; height: 15px; border-radius: 2px; background: #a6e22e; display: inline-block; }
.sf-empty { border: 1px dashed #4a4b3f; border-radius: 12px; padding: 26px 18px; text-align: center;
  color: #a6a28c; background: rgba(39,40,34,0.5); font-size: 0.92rem; }
.sf-kv { display: flex; justify-content: space-between; gap: 12px; padding: 5px 0;
  border-bottom: 1px solid rgba(62,61,50,0.55); font-size: 0.88rem; }
.sf-kv:last-child { border-bottom: none; }
.sf-kv > span:first-child { color: #a6a28c; flex-shrink: 0; }
.sf-kv > span:last-child { color: #f8f8f2; text-align: right; word-break: break-word; }
.sf-alert { border-radius: 12px; padding: 14px 18px; margin: 4px 0 14px 0; border: 1px solid; }
.sf-alert.human { background: rgba(249,38,114,0.10); border-color: rgba(249,38,114,0.75);
  box-shadow: 0 0 0 1px rgba(249,38,114,0.15) inset; }
.sf-alert.animal { background: rgba(166,226,46,0.09); border-color: rgba(166,226,46,0.70); }
.sf-alert-title { font-size: 1.02rem; font-weight: 800; letter-spacing: 0.03em; }
.sf-alert-msg { margin-top: 4px; font-size: 0.93rem; color: #f8f8f2; font-weight: 600; }
.sf-mode-banner { border-radius: 10px; padding: 11px 14px; margin: 0 0 14px 0;
  border: 1px solid rgba(253,151,31,0.65); background: rgba(253,151,31,0.09);
  color: #ffc879; font-size: 0.86rem; line-height: 1.5; }
.sf-mode-banner b { color: #fd971f; letter-spacing: 0.05em; }
.sf-mode-banner.hardware { border-color: rgba(102,217,239,0.6); background: rgba(102,217,239,0.08); color: #9fe8f5; }
.sf-det-row { display: grid; grid-template-columns: 1.3fr auto auto; gap: 10px; align-items: center;
  padding: 6px 0; border-bottom: 1px solid rgba(62,61,50,0.55); font-size: 0.86rem; }
.sf-det-row:last-child { border-bottom: none; }
.sf-table { border: 1px solid #3e3d32; border-radius: 12px; overflow: hidden; background: #272822; }
.sf-tr { display: grid; grid-template-columns: 1.35fr 1.45fr 1.35fr 0.65fr 0.55fr 1.35fr; gap: 10px;
  padding: 9px 14px; border-bottom: 1px solid rgba(62,61,50,0.6); font-size: 0.85rem; align-items: center; }
.sf-tr:last-child { border-bottom: none; }
.sf-tr.sf-th { background: #2f3129; color: #a6a28c; font-size: 0.68rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.08em; }
.sf-mono { font-family: Consolas, "Courier New", monospace; font-size: 0.82rem; }
.sf-image-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px;
  margin-top: 4px; font-size: 0.76rem; color: #a6a28c; }
.sf-gallery-img { border-radius: 9px; border: 1px solid #3e3d32; overflow: hidden; }
.sf-chip { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.74rem;
  border: 1px solid #4a4b3f; background: #2f3129; color: #d9d7c7; margin: 0 4px 4px 0; }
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
        rows = [
            ("Mode", badge("SIMULATION", "amber") if sim_mode else badge("HARDWARE", "cyan")),
            ("Camera", badge("CONNECTED", "green") if camera_connected else badge("OFFLINE", "gray")),
            ("AI Model", badge("LOADED", "green") if model_loaded else badge("NOT LOADED", "pink")),
            ("Monitoring", badge("ACTIVE", "green") if monitoring else badge("IDLE", "gray")),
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
    page_header(
        "AI Object Detection",
        "Upload an image to test local YOLO detection and human / animal classification.",
        badge(f"Model: {detector.model_name}", "cyan")
        + (badge("Model loaded", "green") if detector.is_loaded else badge("Model not loaded", "pink")),
    )

    if not detector.is_loaded:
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
            f'<b style="color:#a6e22e">{len(events)}</b> event(s) from the local SQLite database.</div>',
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
            info += f' &nbsp;&middot;&nbsp; <span style="color:#ff6b6b">Last error: {esc(str(cam_error))}</span>'
        st.markdown(
            f'<div class="sf-card"><div class="sf-label">Laptop webcam</div>'
            f'<div class="sf-sub" style="margin-top:6px; color:#d9d7c7">{info}</div></div>',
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
            alert_sound = st.checkbox(
                "Alert Sound",
                value=str(settings.get("alert_sound", "true")).lower() in ("1", "true", "yes", "on"),
                help="Play a local beep when an intrusion is detected.",
            )
            st.markdown(
                '<div class="sf-sub" style="margin-top:8px">Model path: '
                f'<span class="sf-mono">{esc(str(settings.get("model_path", "")))}</span><br>'
                "Alerts are local only (screen alert and optional sound). No cloud notifications.</div>",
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
            db.set_setting("alert_sound", str(bool(alert_sound)).lower())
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

    # --------------------------------------------------------------- alerts
    section_title("Alert Sound Test")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">Plays the local alert sound file '
        f'<span class="sf-mono">{esc(str(resolve_path("assets/sounds/alert.wav")))}</span> '
        "using Windows sound playback. No internet is used.</div>",
        unsafe_allow_html=True,
    )
    if st.button("Play Alert Sound", key="settings_test_sound"):
        played = mgr.event_manager.alert_system.play_sound()
        if played:
            flash_message("settings_message", "Alert sound played locally.", "success")
        else:
            flash_message(
                "settings_message",
                "Sound playback is not available on this system. On-screen alerts still work.",
                "warning",
            )
        rerun_app()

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
    elif page == "Settings":
        page_settings()


if __name__ == "__main__":
    main()
