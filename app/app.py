# app/app.py
"""Handwritten Arabic-Indic Digits — Gradio demo."""

import html
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2
import numpy as np
import gradio as gr

from pipeline import recognize_number
from models.custom_cnn import CustomCNNWrapper
from models.resnet_wrapper import ResNetWrapper
from models.ensemble import EnsembleWrapper

SAVED = PROJECT_ROOT / "saved_models"
RESNET_SIZE = 224
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"

MODEL_LABELS = {
    "Auto": "Auto · CNN + ResNet18",
    "Custom CNN": "Custom CNN · Fast",
    "ResNet18": "ResNet18 · Accurate",
}

SHORT_MODEL_LABELS = {
    "Auto": "Ensemble",
    "Custom CNN": "Custom CNN",
    "ResNet18": "ResNet18",
}

ORIENTATION_CHOICES = [
    ("Auto", "auto"),
    ("0° upright", "0"),
    ("90° CW", "90"),
    ("180°", "180"),
    ("90° CCW", "270"),
]

# ---- load each model once, only if its weights exist ----
MODELS = {}
if (SAVED / "custom_cnn.pt").exists():
    MODELS["Custom CNN"] = CustomCNNWrapper(SAVED / "custom_cnn.pt")
if (SAVED / "resnet18.pt").exists():
    MODELS["ResNet18"] = ResNetWrapper(SAVED / "resnet18.pt", size=RESNET_SIZE)
if "Custom CNN" in MODELS and "ResNet18" in MODELS:
    MODELS["Auto"] = EnsembleWrapper(
        [MODELS["Custom CNN"], MODELS["ResNet18"]],
        weights=[0.5, 0.5],
    )

MODEL_ORDER = [k for k in ("Auto", "Custom CNN", "ResNet18") if k in MODELS]
print("loaded models:", MODEL_ORDER, flush=True)
if not MODELS:
    raise SystemExit("No trained weights found in saved_models/. Train a model first.")

# Warm up so the first real request is not slowed down by CUDA/cuDNN setup.
for _model in MODELS.values():
    _model(np.zeros((1, 28, 28), dtype=np.float32))


def to_arabic(number: str) -> str:
    return "".join(ARABIC_DIGITS[int(ch)] for ch in str(number) if ch.isdigit())


def placeholder_card(
    title: str = "Detected number",
    message: str = "Your number will appear here",
    hint: str = "Upload a photo or take one with your camera to get started.",
) -> str:
    return f"""
    <div class="result-card result-card-empty">
      <div class="result-top">
        <span class="result-eyebrow">{title}</span>
        <span class="status-pill"><i></i> waiting</span>
      </div>
      <div class="empty-visual">
        <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
          <path d="M8 16V9a1 1 0 0 1 1-1h7M40 16V9a1 1 0 0 0-1-1h-7M8 32v7a1 1 0 0 0 1 1h7M40 32v7a1 1 0 0 1-1 1h-7"/>
          <path d="M10 24h28"/>
        </svg>
      </div>
      <div class="result-placeholder">{message}</div>
      <div class="result-hint">{hint}</div>
    </div>
    """


def empty_details(message: str = "No results yet") -> str:
    return f'<div class="details-empty">{message}</div>'


def run(image, model_name, orientation_name):
    if image is None:
        return (
            placeholder_card(),
            None,
            [],
            empty_details("Upload an image or open the camera first"),
        )

    if image.ndim == 2:
        gray = image
    else:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    orientation_name = orientation_name or "auto"
    forced_orientation = None if orientation_name == "auto" else int(orientation_name)
    detector = MODELS.get("Auto")
    res = recognize_number(
        gray,
        MODELS[model_name],
        orientation=forced_orientation,
        orientation_model=detector,
    )
    annotated = cv2.cvtColor(res["debug_image"], cv2.COLOR_BGR2RGB)

    if not res["digits"]:
        return (
            placeholder_card(
                title="No digits found",
                message="I couldn't find a clear number in this image",
                hint="Try a sharper photo, better lighting, or make sure the digits are inside the frame.",
            ),
            annotated,
            [],
            empty_details("No digits were detected"),
        )

    number = res["number"]
    arabic = to_arabic(number)
    orientation = int(res.get("orientation", 0))
    display_model = MODEL_LABELS.get(model_name, model_name)
    short_model = SHORT_MODEL_LABELS.get(model_name, model_name)
    probs = res["probs"]
    if probs is not None:
        conf = probs.max(axis=1)
    else:
        conf = np.ones(len(res["digits"]), dtype=np.float32)
    avg_conf = float(conf.mean()) if len(conf) else 0.0

    chips = "".join(
        f'<span class="digit-chip"><b>{d}</b><small>{c:.0%}</small></span>'
        for d, c in zip(res["digits"], conf)
    )

    if orientation:
        mode = "Auto-rotated" if res.get("auto_rotated") else "Rotated"
        rotate_note = f'<div class="rotate-note">↻ {mode} {orientation}°</div>'
        orientation_detail = f"{'Auto' if res.get('auto_rotated') else 'Manual'} {orientation}°"
    else:
        rotate_note = ""
        orientation_detail = "Upright"

    result_html = f"""
    <div class="result-card">
      <div class="result-top">
        <span class="result-eyebrow">Detected number</span>
        <span class="conf-badge">{avg_conf:.0%} confidence</span>
      </div>
      <div class="result-number {'long' if len(number) > 6 else ''}" dir="ltr">{html.escape(number)}</div>
      <div class="result-alt">Arabic-Indic <b dir="ltr">{arabic}</b></div>
      {rotate_note}
      <div class="avg-bar"><i style="width:{avg_conf * 100:.1f}%"></i></div>
      <div class="digit-chips">{chips}</div>
    </div>
    """

    crops = [
        (
            (crop * 255).astype(np.uint8),
            f"{d} · {c:.0%}",
        )
        for crop, d, c in zip(res["crops"], res["digits"], conf)
    ]

    details_html = f"""
    <div class="details-grid">
      <div class="detail-box"><span>Digits</span><b>{len(res['digits'])}</b></div>
      <div class="detail-box"><span>Inference</span><b>{res['inference_ms']:.2f} ms</b></div>
      <div class="detail-box"><span>Model</span><b title="{html.escape(display_model)}">{html.escape(short_model)}</b></div>
      <div class="detail-box"><span>Avg. confidence</span><b>{avg_conf:.0%}</b></div>
      <div class="detail-box"><span>Orientation</span><b>{orientation_detail}</b></div>
    </div>
    """

    return result_html, annotated, crops, details_html


def reset():
    return None, "auto", placeholder_card(), None, [], empty_details()


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

body.dark {
    --app-bg: #060b16;
    --app-surface: #0b1424;
    --app-surface-2: #0f1a2e;
    --app-border: #1b2a44;
    --app-text: #e9f0fb;
    --app-muted: #8fa3c4;
    --app-cyan: #22d3ee;
    --app-violet: #a78bfa;

    --body-background-fill: #060b16 !important;
    --background-fill-primary: #060b16 !important;
    --background-fill-secondary: #0b1424 !important;
    --block-background-fill: #0b1424 !important;
    --block-border-color: #1b2a44 !important;
    --border-color-primary: #1b2a44 !important;
    --body-text-color: #e9f0fb !important;
    --body-text-color-subdued: #8fa3c4 !important;
    --input-background-fill: #0a1220 !important;
    --color-accent: #22d3ee !important;
    --color-accent-soft: rgba(34, 211, 238, .12) !important;
    --button-primary-background-fill: #2563eb !important;
    --button-primary-text-color: #ffffff !important;
    --button-secondary-background-fill: #16233a !important;
    --button-secondary-text-color: #e9f0fb !important;
}

body:not(.dark) {
    --app-bg: #f3f6fc;
    --app-surface: #ffffff;
    --app-surface-2: #f5f8ff;
    --app-border: #dfe7f4;
    --app-text: #0b172a;
    --app-muted: #5f6f8a;
    --app-cyan: #0891b2;
    --app-violet: #7c3aed;

    --body-background-fill: #f3f6fc !important;
    --background-fill-primary: #f3f6fc !important;
    --background-fill-secondary: #ffffff !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #dfe7f4 !important;
    --border-color-primary: #dfe7f4 !important;
    --body-text-color: #0b172a !important;
    --body-text-color-subdued: #5f6f8a !important;
    --input-background-fill: #f7faff !important;
    --color-accent: #0891b2 !important;
    --color-accent-soft: rgba(8, 145, 178, .1) !important;
    --button-primary-background-fill: #2563eb !important;
    --button-primary-text-color: #ffffff !important;
    --button-secondary-background-fill: #eef3fb !important;
    --button-secondary-text-color: #0b172a !important;
}

html, body {
    background: var(--app-bg) !important;
    color-scheme: dark;
}

body {
    margin: 0;
}

body, .gradio-container, button, input, textarea, select {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

body:not(.dark) {
    color-scheme: light;
}

.gradio-container {
    width: 100% !important;
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 22px 20px 30px !important;
    background: transparent !important;
    direction: ltr;
}
/* Gradio wraps the app in .main with max-width: 768px, which made the whole
   page look narrow on desktop.  Let our container decide the width instead. */
.gradio-container > .main {
    width: 100% !important;
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 0 !important;
}

h1, h2, h3, .brand-name, .result-number, .result-placeholder,
.hero-stat b, .pipe-num, .model-stats b, .detail-box b {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
}

/* ---------- top bar ---------- */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 2px 2px 16px;
}
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-mark {
    width: 46px;
    height: 46px;
    flex: 0 0 46px;
    display: grid;
    place-items: center;
    border-radius: 15px;
    color: #06101f;
    background: linear-gradient(135deg, #67e8f9, #a78bfa);
    box-shadow: 0 10px 24px rgba(34, 211, 238, .25);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -.04em;
}
.brand-name {
    color: var(--app-text);
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -.03em;
    line-height: 1.2;
}
.brand-name span {
    color: var(--app-cyan);
}
.brand-sub {
    margin-top: 2px;
    color: var(--app-muted);
    font-size: 11.5px;
    letter-spacing: .02em;
}
.topbar-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: flex-end;
}
.meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 12px;
    border: 1px solid var(--app-border);
    border-radius: 999px;
    background: var(--app-surface);
    color: var(--app-muted);
    font-size: 11.5px;
    font-weight: 500;
    white-space: nowrap;
}
.meta-pill .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 0 4px rgba(52, 211, 153, .12);
}

/* ---------- hero ---------- */
.hero {
    position: relative;
    display: block;
    overflow: hidden;
    padding: 42px 40px;
    text-align: center;
    border-radius: 28px;
    border: 1px solid rgba(103, 232, 249, .14);
    color: #fff;
    background:
        radial-gradient(900px 380px at 92% -10%, rgba(34, 211, 238, .22), transparent 60%),
        radial-gradient(700px 420px at 0% 110%, rgba(139, 92, 246, .26), transparent 60%),
        linear-gradient(135deg, #0a1428 0%, #0d1830 55%, #101a36 100%);
    box-shadow: 0 24px 60px rgba(2, 8, 23, .35);
}
.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(148, 163, 184, .055) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, .055) 1px, transparent 1px);
    background-size: 42px 42px;
    -webkit-mask-image: radial-gradient(ellipse at 30% 40%, black, transparent 75%);
    mask-image: radial-gradient(ellipse at 30% 40%, black, transparent 75%);
    pointer-events: none;
}
.hero-copy {
    position: relative;
    z-index: 1;
    max-width: 820px;
    margin: 0 auto;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border: 1px solid rgba(103, 232, 249, .22);
    border-radius: 999px;
    background: rgba(8, 145, 178, .12);
    color: #a5f3fc;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: .1em;
    text-transform: uppercase;
}
.hero-badge .pulse {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #22d3ee;
    box-shadow: 0 0 0 4px rgba(34, 211, 238, .15);
    animation: pulse 2.4s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 4px rgba(34, 211, 238, .15); }
    50% { box-shadow: 0 0 0 7px rgba(34, 211, 238, .04); }
}
.hero h1 {
    margin: 16px auto 12px;
    max-width: 720px;
    color: #f8fafc;
    font-size: clamp(30px, 4vw, 50px);
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -.035em;
}
.hero h1 span {
    background: linear-gradient(90deg, #67e8f9, #a78bfa 60%, #f0abfc);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.hero p {
    max-width: 680px;
    margin: 0 auto;
    color: #aebdd6;
    font-size: 14.5px;
    line-height: 1.8;
}
.hero-stats {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 28px;
    margin-top: 24px;
}
.hero-stat b {
    display: block;
    color: #f8fafc;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -.02em;
}
.hero-stat span {
    color: #8fa3c4;
    font-size: 11px;
}
/* ---------- workspace ---------- */
.workspace {
    align-items: stretch;
    margin-top: 22px;
}
.workspace > .column {
    display: flex;
    flex-direction: column;
}
.panel {
    padding: 20px !important;
    border: 1px solid var(--app-border) !important;
    border-radius: 24px !important;
    background: var(--app-surface) !important;
    box-shadow: 0 14px 40px rgba(2, 8, 23, .12);
}
.panel-head {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
}
.step-num {
    display: grid;
    place-items: center;
    width: 34px;
    height: 34px;
    flex: 0 0 34px;
    border: 1px solid rgba(34, 211, 238, .22);
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(34, 211, 238, .14), rgba(139, 92, 246, .14));
    color: var(--app-cyan);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: .06em;
}
.panel-title {
    color: var(--app-text);
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -.015em;
}
.panel-sub {
    margin-top: 1px;
    color: var(--app-muted);
    font-size: 11.5px;
}

/* ---------- input ---------- */
#digit-image {
    overflow: hidden;
    border: 1px solid var(--app-border) !important;
    border-radius: 17px !important;
    background: var(--app-surface-2) !important;
}
#digit-image .image-container {
    min-height: 330px;
}
#digit-image button[aria-label="Capture from camera"] {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: auto !important;
    min-width: 98px !important;
    height: 36px !important;
    padding: 0 14px !important;
    border: 1px solid rgba(255, 255, 255, .2) !important;
    border-radius: 999px !important;
    gap: 6px;
    white-space: nowrap;
    color: #fff !important;
    background: linear-gradient(135deg, #0891b2, #4f46e5) !important;
    box-shadow: 0 6px 18px rgba(8, 145, 178, .35);
}
#digit-image button[aria-label="Capture from camera"]::after {
    content: "Camera";
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    font-weight: 600;
    line-height: 1;
}
#digit-image button[aria-label="Capture from camera"] svg {
    flex: 0 0 17px;
    width: 17px;
    height: 17px;
}
#digit-image button[aria-label="Capture from camera"]:hover {
    filter: brightness(1.1);
}
.selectors {
    align-items: end;
    gap: 10px;
    margin-top: 2px;
}
.selectors > .form {
    flex-wrap: nowrap !important;
    gap: 10px !important;
}
.selectors > .form > .block {
    width: 0 !important;
    min-width: 0 !important;
}
.controls {
    align-items: end;
    gap: 10px;
    margin-top: 14px;
}
.recognize-btn {
    border: 0 !important;
    background: linear-gradient(135deg, #0891b2, #4f46e5) !important;
    color: #fff !important;
    font-weight: 700 !important;
    box-shadow: 0 10px 24px rgba(8, 145, 178, .28) !important;
}
.recognize-btn:hover {
    filter: brightness(1.08);
}
.hint {
    margin-top: 12px;
    padding: 11px 14px;
    border: 1px solid var(--app-border);
    border-radius: 13px;
    background: var(--app-surface-2);
    color: var(--app-muted);
    font-size: 12px;
    line-height: 1.7;
}
.hint b {
    color: var(--app-text);
    font-weight: 600;
}

/* ---------- result ---------- */
.result-card {
    position: relative;
    overflow: hidden;
    min-height: 236px;
    padding: 22px;
    border: 1px solid rgba(56, 189, 248, .16);
    border-radius: 18px;
    color: #eaf2ff;
    background:
        radial-gradient(600px 200px at 100% 0%, rgba(34, 211, 238, .12), transparent 60%),
        linear-gradient(150deg, #0b1424, #0a1120);
}
.result-card::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(148, 163, 184, .045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, .045) 1px, transparent 1px);
    background-size: 34px 34px;
    pointer-events: none;
}
.result-card > * {
    position: relative;
    z-index: 1;
}
.result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}
.result-eyebrow {
    color: #7dd3fc;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
}
.conf-badge {
    padding: 5px 11px;
    border: 1px solid rgba(52, 211, 153, .22);
    border-radius: 999px;
    background: rgba(16, 185, 129, .1);
    color: #6ee7b7;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border: 1px solid rgba(148, 163, 184, .16);
    border-radius: 999px;
    color: #8fa3c4;
    font-size: 10px;
    letter-spacing: .04em;
}
.status-pill i {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #fbbf24;
}
.result-number {
    margin: 12px 0 0;
    color: transparent;
    background: linear-gradient(90deg, #f8fafc 8%, #67e8f9 55%, #a78bfa);
    -webkit-background-clip: text;
    background-clip: text;
    font-size: clamp(54px, 8vw, 84px);
    font-weight: 700;
    line-height: 1;
    letter-spacing: .02em;
}
.result-number.long {
    font-size: clamp(38px, 6vw, 58px);
    letter-spacing: 0;
}
.result-alt {
    margin-top: 8px;
    color: #8fa3c4;
    font-size: 11.5px;
    letter-spacing: .05em;
}
.result-alt b {
    margin-left: 4px;
    color: #c7d2fe;
    font-weight: 600;
    letter-spacing: .12em;
}
.rotate-note {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    margin-top: 8px;
    padding: 4px 9px;
    border: 1px solid rgba(251, 191, 36, .22);
    border-radius: 999px;
    background: rgba(251, 191, 36, .08);
    color: #fcd34d;
    font-size: 10.5px;
    font-weight: 600;
}
.avg-bar {
    height: 5px;
    margin: 15px 0 12px;
    overflow: hidden;
    border-radius: 999px;
    background: rgba(148, 163, 184, .14);
}
.avg-bar i {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(90deg, #22d3ee, #818cf8, #c084fc);
}
.digit-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
}
.digit-chip {
    display: inline-flex;
    align-items: baseline;
    gap: 6px;
    padding: 5px 9px;
    border: 1px solid rgba(148, 163, 184, .14);
    border-radius: 9px;
    background: rgba(148, 163, 184, .08);
}
.digit-chip b {
    color: #f8fafc;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
}
.digit-chip small {
    color: #7dd3fc;
    font-size: 10px;
}
.result-card-empty {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    justify-content: center;
    gap: 8px;
}
.empty-visual {
    display: grid;
    place-items: center;
    width: 52px;
    height: 52px;
    margin: 6px 0 4px;
    border: 1px solid rgba(34, 211, 238, .16);
    border-radius: 14px;
    background: rgba(34, 211, 238, .08);
    color: #67e8f9;
}
.empty-visual svg {
    width: 28px;
    height: 28px;
}
.result-placeholder {
    color: #f8fafc;
    font-size: 19px;
    font-weight: 600;
    letter-spacing: -.015em;
}
.result-hint {
    max-width: 380px;
    color: #8fa3c4;
    font-size: 12.5px;
    line-height: 1.7;
}
.details-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 7px;
    margin-top: 12px;
}
.detail-box {
    padding: 9px 8px;
    border: 1px solid var(--app-border);
    border-radius: 12px;
    background: var(--app-surface-2);
}
.detail-box span {
    display: block;
    color: var(--app-muted);
    font-size: 9.5px;
    font-weight: 500;
    letter-spacing: .06em;
    text-transform: uppercase;
}
.detail-box b {
    display: block;
    margin-top: 2px;
    color: var(--app-text);
    font-size: 13px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.details-empty {
    margin-top: 12px;
    padding: 12px 14px;
    border: 1px dashed var(--app-border);
    border-radius: 12px;
    background: var(--app-surface-2);
    color: var(--app-muted);
    font-size: 12px;
    text-align: center;
}
.result-tabs {
    margin-top: 12px;
}
.annotated, .crops {
    overflow: hidden;
    border-radius: 14px !important;
}
.crops .grid-wrap, .crops .grid-container {
    direction: ltr;
}

/* ---------- sections ---------- */
.section {
    margin-top: 30px;
}
.section-head {
    display: block;
    margin-bottom: 16px;
}
.section-eyebrow {
    color: var(--app-cyan);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
}
.section-head h2 {
    margin: 5px 0 0;
    color: var(--app-text);
    font-size: clamp(22px, 3vw, 30px);
    font-weight: 700;
    letter-spacing: -.03em;
}
.section-head p {
    max-width: 620px;
    margin: 8px 0 0;
    color: var(--app-muted);
    font-size: 12.5px;
    line-height: 1.7;
    text-align: left;
}

/* ---------- pipeline ---------- */
.pipeline {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
    gap: 10px;
    align-items: stretch;
}
.pipe-step {
    padding: 16px;
    border: 1px solid var(--app-border);
    border-radius: 16px;
    background: var(--app-surface);
}
.pipe-num {
    display: inline-block;
    margin-bottom: 9px;
    color: var(--app-cyan);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: .12em;
}
.pipe-step b {
    display: block;
    color: var(--app-text);
    font-size: 14px;
    font-weight: 600;
}
.pipe-step small {
    color: var(--app-muted);
    font-size: 11.5px;
    line-height: 1.5;
}
.pipe-arrow {
    display: grid;
    place-items: center;
    color: var(--app-muted);
    font-size: 17px;
}

/* ---------- model cards ---------- */
.model-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
}
.model-card {
    padding: 20px;
    border: 1px solid var(--app-border);
    border-radius: 18px;
    background: var(--app-surface);
}
.model-card-accent {
    border-color: rgba(139, 92, 246, .22);
    background:
        radial-gradient(500px 200px at 95% 0%, rgba(139, 92, 246, .1), transparent 60%),
        var(--app-surface);
}
.model-head {
    display: flex;
    align-items: center;
    gap: 11px;
}
.model-badge {
    display: grid;
    place-items: center;
    width: 38px;
    height: 38px;
    flex: 0 0 38px;
    border-radius: 11px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 11.5px;
    font-weight: 700;
}
.model-badge.cyan {
    border: 1px solid rgba(34, 211, 238, .18);
    background: rgba(34, 211, 238, .1);
    color: #67e8f9;
}
.model-badge.violet {
    border: 1px solid rgba(139, 92, 246, .2);
    background: rgba(139, 92, 246, .1);
    color: #c4b5fd;
}
.model-name b {
    display: block;
    color: var(--app-text);
    font-size: 15px;
    font-weight: 600;
}
.model-name small {
    color: var(--app-muted);
    font-size: 11px;
}
.tag {
    margin-left: auto;
    padding: 4px 9px;
    border-radius: 999px;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    white-space: nowrap;
}
.tag.cyan {
    border: 1px solid rgba(34, 211, 238, .18);
    background: rgba(34, 211, 238, .1);
    color: #67e8f9;
}
.tag.violet {
    border: 1px solid rgba(139, 92, 246, .2);
    background: rgba(139, 92, 246, .1);
    color: #c4b5fd;
}
.arch-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin: 16px 0;
}
.arch-flow span {
    padding: 5px 8px;
    border: 1px solid var(--app-border);
    border-radius: 7px;
    background: var(--app-surface-2);
    color: var(--app-text);
    font-size: 10.5px;
    font-weight: 600;
}
.arch-flow i {
    color: var(--app-muted);
    font-style: normal;
    font-size: 11px;
}
.model-stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    padding-top: 12px;
    border-top: 1px solid var(--app-border);
}
.model-stats b {
    display: block;
    color: var(--app-text);
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -.02em;
}
.model-stats span {
    color: var(--app-muted);
    font-size: 10.5px;
}

/* ---------- accordion / footer ---------- */
.accordion {
    overflow: hidden;
    margin-top: 26px;
    border: 1px solid var(--app-border) !important;
    border-radius: 16px !important;
    background: var(--app-surface) !important;
}
.accordion .prose {
    color: var(--app-muted) !important;
    font-size: 13px;
    line-height: 1.8;
}
.accordion .prose strong {
    color: var(--app-text);
}
.app-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin: 26px 0 6px;
    padding-top: 18px;
    border-top: 1px solid var(--app-border);
    color: var(--app-muted);
    font-size: 11.5px;
}
.app-footer b {
    color: var(--app-text);
    font-weight: 600;
}

@media (prefers-reduced-motion: reduce) {
    .hero-badge .pulse {
        animation: none;
    }
}

@media (max-width: 980px) {
    .hero {
        padding: 30px 26px;
    }
    .section-head {
        display: block;
    }
    .section-head p {
        margin-top: 8px;
        text-align: left;
    }
    .pipeline {
        grid-template-columns: 1fr 1fr;
    }
    .pipe-arrow {
        display: none;
    }
    .model-grid {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 640px) {
    .gradio-container {
        padding: 14px 12px 22px !important;
    }
    .topbar-meta {
        display: none;
    }
    .brand-mark {
        width: 40px;
        height: 40px;
        flex-basis: 40px;
        border-radius: 13px;
        font-size: 17px;
    }
    .hero {
        padding: 24px 20px;
        border-radius: 22px;
    }
    .hero h1 {
        font-size: 30px;
    }
    .hero-stats {
        gap: 18px;
    }
    .panel {
        padding: 14px !important;
        border-radius: 19px !important;
    }
    .details-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .pipeline {
        grid-template-columns: 1fr;
    }
    .result-number {
        font-size: 56px;
    }
}
"""

TOPBAR_HTML = """
<div class="topbar">
  <div class="brand">
    <div class="brand-mark">A</div>
    <div class="brand-text">
      <div class="brand-name">Arabic-Indic Digits<span>.</span></div>
      <div class="brand-sub">Handwritten recognition</div>
    </div>
  </div>
  <div class="topbar-meta">
    <span class="meta-pill"><i class="dot"></i> Auto ensemble ready</span>
    <span class="meta-pill">CNN &nbsp;·&nbsp; ResNet18</span>
  </div>
</div>
"""

HERO_HTML = """
<div class="hero">
  <div class="hero-copy">
    <div class="hero-badge"><span class="pulse"></span> Handwritten · Computer Vision</div>
    <h1>Read handwritten <span>Arabic-Indic digits</span> from any photo.</h1>
    <p>
      Upload an image or capture one with your camera. The pipeline segments every
      digit, auto-corrects rotated photos, and classifies the number with a CNN,
      ResNet18, or both.
    </p>
    <div class="hero-stats">
      <div class="hero-stat"><b>99.6%</b><span>Best test accuracy</span></div>
      <div class="hero-stat"><b>1.3 ms</b><span>Per digit · CNN</span></div>
      <div class="hero-stat"><b>70k</b><span>Training samples</span></div>
    </div>
  </div>
</div>
"""

PIPELINE_HTML = """
<div class="section">
  <div class="section-head">
    <div>
      <div class="section-eyebrow">Pipeline</div>
      <h2>From photo to number</h2>
    </div>
    <p>Every image follows the same four-stage computer-vision pipeline before the classifier makes a prediction.</p>
  </div>
  <div class="pipeline">
    <div class="pipe-step">
      <span class="pipe-num">01</span>
      <b>Capture</b>
      <small>Upload, paste, or use the webcam.</small>
    </div>
    <span class="pipe-arrow">→</span>
    <div class="pipe-step">
      <span class="pipe-num">02</span>
      <b>Segment</b>
      <small>Detect and isolate each digit.</small>
    </div>
    <span class="pipe-arrow">→</span>
    <div class="pipe-step">
      <span class="pipe-num">03</span>
      <b>Normalize</b>
      <small>Crop, center, and resize to 28×28.</small>
    </div>
    <span class="pipe-arrow">→</span>
    <div class="pipe-step">
      <span class="pipe-num">04</span>
      <b>Classify</b>
      <small>Predict one of ten digit classes.</small>
    </div>
  </div>
</div>
"""

MODELS_HTML = """
<div class="section">
  <div class="section-head">
    <div>
      <div class="section-eyebrow">Architecture</div>
      <h2>Two models, one interface</h2>
    </div>
    <p>The default <b>Auto</b> mode averages both models. You can also pick the compact CNN for speed or ResNet18 alone.</p>
  </div>
  <div class="model-grid">
    <article class="model-card">
      <div class="model-head">
        <div class="model-badge cyan">CNN</div>
        <div class="model-name">
          <b>Custom CNN</b>
          <small>Trained from scratch · compact</small>
        </div>
        <span class="tag cyan">Fast</span>
      </div>
      <div class="arch-flow">
        <span>28×28</span><i>→</i>
        <span>Conv 28</span><i>→</i>
        <span>Conv 64</span><i>→</i>
        <span>FC 128</span><i>→</i>
        <span>10</span>
      </div>
      <div class="model-stats">
        <div><b>99.33%</b><span>test accuracy</span></div>
        <div><b>1.68 MB</b><span>weights</span></div>
        <div><b>1.3 ms</b><span>per digit</span></div>
      </div>
    </article>
    <article class="model-card model-card-accent">
      <div class="model-head">
        <div class="model-badge violet">R18</div>
        <div class="model-name">
          <b>ResNet18</b>
          <small>ImageNet backbone · fine-tuned</small>
        </div>
        <span class="tag violet">Accurate</span>
      </div>
      <div class="arch-flow">
        <span>28×28</span><i>→</i>
        <span>224×224</span><i>→</i>
        <span>ResNet-18</span><i>→</i>
        <span>FC 10</span>
      </div>
      <div class="model-stats">
        <div><b>99.63%</b><span>test accuracy</span></div>
        <div><b>44.8 MB</b><span>weights</span></div>
        <div><b>7.3 ms</b><span>per digit</span></div>
      </div>
    </article>
  </div>
</div>
"""

FOOTER_HTML = """
<div class="app-footer">
  <span><b>Handwritten Arabic-Indic Digits</b> · CNN &amp; ResNet18</span>
  <span>Computer Vision project · Gradio</span>
</div>
"""


with gr.Blocks(title="Handwritten Arabic-Indic Digits") as demo:
    gr.HTML(TOPBAR_HTML)
    gr.HTML(HERO_HTML)

    with gr.Row(elem_classes=["workspace"]):
        with gr.Column(scale=5, elem_classes=["panel"]):
            gr.HTML(
                """
                <div class="panel-head">
                  <span class="step-num">01</span>
                  <div>
                    <div class="panel-title">Input image</div>
                    <div class="panel-sub">Upload a photo or capture one with your camera</div>
                  </div>
                </div>
                """
            )
            image = gr.Image(
                type="numpy",
                image_mode="RGB",
                sources=["upload", "webcam", "clipboard"],
                label=None,
                show_label=False,
                height=360,
                elem_id="digit-image",
                webcam_options=gr.WebcamOptions(
                    mirror=False,
                    constraints={"facingMode": {"ideal": "environment"}},
                ),
            )

            gr.HTML('<div style="height:12px"></div>')
            with gr.Row(elem_classes=["selectors"]):
                model = gr.Dropdown(
                    choices=[(MODEL_LABELS[k], k) for k in MODEL_ORDER],
                    value=MODEL_ORDER[0],
                    label="Model",
                    scale=2,
                )
                orientation = gr.Dropdown(
                    choices=ORIENTATION_CHOICES,
                    value="auto",
                    label="Orientation",
                    scale=1,
                )
            with gr.Row(elem_classes=["controls"]):
                predict = gr.Button(
                    "Recognize number",
                    variant="primary",
                    size="lg",
                    scale=3,
                    elem_classes=["recognize-btn"],
                )
                clear = gr.Button("Clear", variant="secondary", size="lg", scale=1)

            gr.HTML(
                """
                <div class="hint">
                  <b>Tips:</b> write digits clearly, keep the paper flat, and use
                  even lighting. The <b>Camera</b> button opens your webcam directly.
                  <b>Auto</b> fixes rotated photos; if a photo is upside down,
                  choose the matching <b>Orientation</b> as well.
                </div>
                """
            )

        with gr.Column(scale=6, elem_classes=["panel"]):
            gr.HTML(
                """
                <div class="panel-head">
                  <span class="step-num">02</span>
                  <div>
                    <div class="panel-title">Result</div>
                    <div class="panel-sub">The number recognized by the model</div>
                  </div>
                </div>
                """
            )
            result_html = gr.HTML(placeholder_card())
            with gr.Tabs(elem_classes=["result-tabs"]):
                with gr.Tab("Annotated image"):
                    annotated = gr.Image(
                        label=None,
                        show_label=False,
                        interactive=False,
                        height=255,
                        elem_classes=["annotated"],
                    )
                with gr.Tab("Digit crops"):
                    gallery = gr.Gallery(
                        label=None,
                        show_label=False,
                        columns=4,
                        rows=2,
                        height=215,
                        object_fit="contain",
                        allow_preview=True,
                        elem_classes=["crops"],
                    )
            details_html = gr.HTML(empty_details())

    gr.HTML(PIPELINE_HTML)
    gr.HTML(MODELS_HTML)

    with gr.Accordion("About this project", open=False, elem_classes=["accordion"]):
        gr.Markdown(
            """
            **Dataset** — 70,138 images: 70,000 Arabic-Indic digits (28×28
            grayscale) from the public CSV dataset, plus 138 handwritten samples
            extracted from a scanned PDF. The CSV images were stored in
            column-major order, so they were transposed to the upright
            orientation before training.

            **Preprocessing** — illumination-normalized soft ink extraction,
            connected-component segmentation with border rescue and fragment
            merging, per-digit cropping, and 28×28 normalization.

            **Models** — the Custom CNN is trained from scratch; ResNet18 uses an
            ImageNet-pretrained backbone with the final layer replaced for ten
            digit classes. **Auto** averages both models. A layout-aware
            orientation stage corrects sideways and upside-down photos.
            """
        )

    gr.HTML(FOOTER_HTML)

    predict.click(
        fn=run,
        inputs=[image, model, orientation],
        outputs=[result_html, annotated, gallery, details_html],
    )
    image.change(
        fn=run,
        inputs=[image, model, orientation],
        outputs=[result_html, annotated, gallery, details_html],
    )
    model.change(
        fn=run,
        inputs=[image, model, orientation],
        outputs=[result_html, annotated, gallery, details_html],
    )
    orientation.change(
        fn=run,
        inputs=[image, model, orientation],
        outputs=[result_html, annotated, gallery, details_html],
    )
    clear.click(
        fn=reset,
        outputs=[image, orientation, result_html, annotated, gallery, details_html],
    )


if __name__ == "__main__":
    port = int(os.environ.get("APP_PORT", os.environ.get("GRADIO_SERVER_PORT", 7860)))
    host = os.environ.get("APP_HOST", "127.0.0.1")
    share = os.environ.get("APP_SHARE", "0") == "1"
    inbrowser = os.environ.get("APP_INBROWSER", "1") == "1"
    demo.launch(
        css=CUSTOM_CSS,
        server_name=host,
        server_port=port,
        share=share,
        inbrowser=inbrowser,
    )