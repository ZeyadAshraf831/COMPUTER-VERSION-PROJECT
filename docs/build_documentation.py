"""Build the English project documentation for Handwritten Arabic-Indic Digits.

The script regenerates the report figures from the processed dataset, the
training histories, and the saved models, then writes a formatted Word
document to docs/Handwritten_Arabic_Indic_Digits_Documentation.docx.

Run from the project root:

    python docs/build_documentation.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
REPORTS = ROOT / "reports"
SAVED = ROOT / "saved_models"
DATA = ROOT / "data/processed"
OUT = DOCS / "Handwritten_Arabic_Indic_Digits_Documentation.docx"

TMP = Path(r"C:\Users\zeyad\AppData\Local\Temp\opencode")
USER_PHOTO = TMP / "user_third_raw_0.jpg"
USER_2379 = TMP / "test_upright.png"

NAVY = RGBColor(0x0B, 0x17, 0x2A)
CYAN = RGBColor(0x08, 0x91, 0xB2)
VIOLET = RGBColor(0x6D, 0x28, 0xD9)
MUTED = RGBColor(0x5F, 0x6F, 0x8A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NAVY_HEX = "0B172A"
CYAN_HEX = "0891B2"
LIGHT_HEX = "F3F6FC"
PALE_CYAN_HEX = "E6F7FB"
BORDER_HEX = "D8E1EE"

ARABIC = "٠١٢٣٤٥٦٧٨٩"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def set_run_font(
    run,
    name: str = "Calibri",
    size: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:cs"), "Arial")
    for tag in ("w:szCs",):
        old = rpr.find(qn(tag))
        if old is not None:
            rpr.remove(old)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(int(round(size * 2))))
    rpr.append(szcs)


def add_bottom_border(paragraph, color: str = "22D3EE", size: int = 8, space: int = 4):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), str(space))
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)


def shade_cell(cell, fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def set_cell_margins(cell, top: int = 80, start: int = 110, bottom: int = 80, end: int = 110):
    tcpr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(value))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcpr.append(mar)


def set_table_borders(table, color: str = BORDER_HEX, size: int = 4):
    tblpr = table._tbl.tblPr
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tblpr.append(borders)


def remove_table_borders(table):
    tblpr = table._tbl.tblPr
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblpr.append(borders)


def set_cell_border(cell, edge: str, color: str, size: int = 24):
    tcpr = cell._tc.get_or_add_tcPr()
    borders = tcpr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcpr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), color)
    borders.append(el)


def add_field(paragraph, field: str, placeholder: str = "1"):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field
    run._r.append(instr)

    run = paragraph.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run._r.append(sep)

    run = paragraph.add_run(placeholder)
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED

    run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def figure_dataset_samples():
    imgs = np.load(DATA / "train/images.npy").reshape(-1, 28, 28)
    labels = np.load(DATA / "train/labels.npy")
    source = np.load(DATA / "train/source.npy")

    fig, axes = plt.subplots(2, 10, figsize=(12.5, 3.0), dpi=200)
    for c in range(10):
        ax = axes[0, c]
        idx = np.where((labels == c) & (source == 0))[0]
        ax.imshow(imgs[idx[0]], cmap="gray", vmin=0, vmax=255)
        ax.set_title(str(c), fontsize=9, pad=2)
        ax.axis("off")

        ax = axes[1, c]
        idx = np.where((labels == c) & (source == 1))[0]
        if len(idx):
            ax.imshow(imgs[idx[0]], cmap="gray", vmin=0, vmax=255)
        else:
            ax.text(0.5, 0.5, "none", ha="center", va="center",
                    fontsize=7, color="#8fa3c4")
        ax.axis("off")

    fig.text(0.012, 0.72, "CSV", rotation=90, va="center", ha="left",
             fontsize=9, fontweight="bold", color="#0b172a")
    fig.text(0.012, 0.27, "PDF", rotation=90, va="center", ha="left",
             fontsize=9, fontweight="bold", color="#0891b2")
    fig.subplots_adjust(left=0.04, right=0.995, top=0.90, bottom=0.02, wspace=0.08, hspace=0.22)
    fig.savefig(ASSETS / "dataset_samples.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_class_distribution():
    info = load_json(DATA / "dataset_info.json")
    hand = info["handwritten_class_counts"]
    totals = []
    for c in range(10):
        total = sum(info["splits"][s]["class_counts"][str(c)] for s in ("train", "val", "test"))
        totals.append(total)
    hand_counts = [int(hand.get(str(c), 0)) for c in range(10)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4), dpi=200,
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(10)
    bars = ax1.bar(x, totals, color="#0b172a", width=0.72)
    ax1.set_title("Total images per class", fontsize=10, pad=8)
    ax1.set_xlabel("Class")
    ax1.set_ylabel("Images")
    ax1.set_xticks(x)
    ax1.set_ylim(0, max(totals) * 1.13)
    for b, v in zip(bars, totals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:,}",
                 ha="center", va="bottom", fontsize=7)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", color="#e6edf7", linewidth=0.8)
    ax1.set_axisbelow(True)

    bars = ax2.bar(x, hand_counts, color="#0891b2", width=0.72)
    ax2.set_title("Handwritten PDF samples per class", fontsize=10, pad=8)
    ax2.set_xlabel("Class")
    ax2.set_ylabel("Images")
    ax2.set_xticks(x)
    ax2.set_ylim(0, max(hand_counts) * 1.25 + 1)
    for b, v in zip(bars, hand_counts):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v),
                 ha="center", va="bottom", fontsize=7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color="#e6edf7", linewidth=0.8)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(ASSETS / "class_distribution.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_training_curves():
    cnn = load_json(REPORTS / "history_cnn.json")
    res = load_json(REPORTS / "history_resnet18.json")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.0), dpi=200)
    for col, (name, hist) in enumerate((("Custom CNN", cnn), ("ResNet18", res))):
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax = axes[0, col]
        ax.plot(epochs, hist["train_acc"], color="#0b172a", linewidth=2, label="Train")
        ax.plot(epochs, hist["val_acc"], color="#0891b2", linewidth=2, label="Validation")
        best = int(np.argmax(hist["val_acc"]))
        ax.scatter([best + 1], [hist["val_acc"][best]], color="#6d28d9", zorder=5, s=28)
        ax.annotate(f"best {hist['val_acc'][best] * 100:.2f}%",
                    xy=(best + 1, hist["val_acc"][best]),
                    xytext=(6, -18), textcoords="offset points",
                    fontsize=7.5, color="#6d28d9")
        ax.set_title(f"{name} — accuracy", fontsize=10, pad=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.93, 1.002)
        ax.grid(color="#e6edf7", linewidth=0.8)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)

        ax = axes[1, col]
        ax.plot(epochs, hist["train_loss"], color="#0b172a", linewidth=2, label="Train")
        ax.plot(epochs, hist["val_loss"], color="#0891b2", linewidth=2, label="Validation")
        ax.set_title(f"{name} — loss", fontsize=10, pad=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy")
        ax.grid(color="#e6edf7", linewidth=0.8)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(ASSETS / "training_curves.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_pipeline():
    fig, ax = plt.subplots(figsize=(12.6, 2.6), dpi=200)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    stages = [
        ("Photo", "upload · camera\nclipboard", "#e6f7fb"),
        ("Preprocess", "soft ink map\nillumination", "#eef2ff"),
        ("Segment", "components\ncluster · merge", "#e6f7fb"),
        ("Normalize", "center · 28×28\nmargin 15%", "#eef2ff"),
        ("Classify", "CNN · ResNet18\nensemble", "#e6f7fb"),
        ("Number", "digits · confidence\nboxes · crops", "#eef2ff"),
    ]
    w, h, gap = 1.72, 1.28, 0.30
    x0, y0 = 0.18, 0.62
    for i, (title, subtitle, color) in enumerate(stages):
        x = x0 + i * (w + gap)
        box = FancyBboxPatch(
            (x, y0), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=color, edgecolor="#c9d6ea", linewidth=1.0,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y0 + h * 0.66, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="#0b172a")
        ax.text(x + w / 2, y0 + h * 0.30, subtitle, ha="center", va="center",
                fontsize=7.2, color="#5f6f8a", linespacing=1.25)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.03, y0 + h / 2),
                (x + w + gap - 0.03, y0 + h / 2),
                arrowstyle="-|>", mutation_scale=12,
                color="#0891b2", linewidth=1.4,
            ))

    ax.text(0.18, 2.22, "FROM A PHONE PHOTO TO A RECOGNIZED NUMBER",
            fontsize=8.5, fontweight="bold", color="#0891b2")
    ax.text(0.18, 0.30,
            "Auto-orientation checks 0°, 90°, 180° and 270° before segmentation; "
            "the manual Orientation control overrides it.",
            fontsize=7.4, color="#5f6f8a")
    fig.tight_layout()
    fig.savefig(ASSETS / "pipeline_diagram.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_cnn_architecture():
    fig, ax = plt.subplots(figsize=(12.6, 1.9), dpi=200)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    blocks = [
        ("Input", "28×28×1", "#e6f7fb"),
        ("Conv 3×3", "28 filters", "#eef2ff"),
        ("MaxPool", "2×2", "#e6f7fb"),
        ("Conv 3×3", "64 filters", "#eef2ff"),
        ("MaxPool", "2×2", "#e6f7fb"),
        ("FC", "128 units", "#eef2ff"),
        ("FC", "10 classes", "#e6f7fb"),
    ]
    w, h, gap = 1.52, 0.90, 0.20
    x0, y0 = 0.18, 0.52
    for i, (title, subtitle, color) in enumerate(blocks):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch(
            (x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=color, edgecolor="#c9d6ea", linewidth=1.0,
        ))
        ax.text(x + w / 2, y0 + h * 0.64, title, ha="center", va="center",
                fontsize=8.4, fontweight="bold", color="#0b172a")
        ax.text(x + w / 2, y0 + h * 0.28, subtitle, ha="center", va="center",
                fontsize=6.8, color="#5f6f8a")
        if i < len(blocks) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.02, y0 + h / 2), (x + w + gap - 0.02, y0 + h / 2),
                arrowstyle="-|>", mutation_scale=9, color="#0891b2", linewidth=1.1,
            ))
    ax.text(0.18, 1.60, "CUSTOM CNN — 419,298 PARAMETERS · 1.68 MB",
            fontsize=8.2, fontweight="bold", color="#0891b2")
    fig.tight_layout()
    fig.savefig(ASSETS / "cnn_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _load_models():
    sys.path.insert(0, str(ROOT / "src"))
    from models.custom_cnn import CustomCNNWrapper
    from models.ensemble import EnsembleWrapper
    from models.resnet_wrapper import ResNetWrapper

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    cnn = CustomCNNWrapper(SAVED / "custom_cnn.pt", device=device)
    res = ResNetWrapper(SAVED / "resnet18.pt", size=224)
    ens = EnsembleWrapper([cnn, res], [0.5, 0.5])
    return cnn, res, ens


def figure_rotation_demo(ens):
    from pipeline import recognize_number

    gray = cv2.cvtColor(cv2.imread(str(USER_2379)), cv2.COLOR_BGR2GRAY)
    rotations = [
        ("0°", None),
        ("90° CW", cv2.ROTATE_90_CLOCKWISE),
        ("180°", cv2.ROTATE_180),
        ("270° CCW", cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.2), dpi=200)
    for ax, (label, code) in zip(axes.flat, rotations):
        img = gray if code is None else cv2.rotate(gray, code)
        result = recognize_number(img, ens, orientation_model=ens)
        vis = result["debug_image"]
        boxes = result["boxes"]
        if boxes:
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[0] + b[2] for b in boxes)
            y1 = max(b[1] + b[3] for b in boxes)
            pad = int(0.18 * max(x1 - x0, y1 - y0))
            crop = vis[max(0, y0 - pad):min(vis.shape[0], y1 + pad),
                       max(0, x0 - pad):min(vis.shape[1], x1 + pad)]
        else:
            crop = vis
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"Input {label}  →  {result['number']}   (auto correction {result['orientation']}°)",
            fontsize=9.5, pad=6,
        )
        ax.axis("off")
    fig.suptitle("Auto-orientation on the handwritten 2379 photo", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(ASSETS / "rotation_demo.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_real_photo(ens):
    from pipeline import recognize_number

    if not USER_PHOTO.exists():
        return False
    gray = cv2.cvtColor(cv2.imread(str(USER_PHOTO)), cv2.COLOR_BGR2GRAY)
    result = recognize_number(gray, ens, orientation_model=ens)
    vis = cv2.cvtColor(result["debug_image"], cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(11.5, 4.8), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.08)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(vis)
    ax1.set_title("Annotated input photo", fontsize=10, pad=6)
    ax1.axis("off")

    inner = gs[0, 1].subgridspec(2, 3, hspace=0.45, wspace=0.25)
    for i, (crop, digit, conf) in enumerate(zip(result["crops"], result["digits"], result["probs"].max(axis=1))):
        ax = fig.add_subplot(inner[i // 3, i % 3])
        ax.imshow(np.clip(crop, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{digit}  ·  {conf:.0%}", fontsize=8.5, pad=3)
        ax.axis("off")
    fig.suptitle(
        f"Real phone photo: {result['number']}  ·  {np.mean(result['probs'].max(axis=1)):.0%} average confidence",
        fontsize=11, y=0.99,
    )
    fig.savefig(ASSETS / "real_photo_result.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def crop_app_screenshot():
    src = ASSETS / "app_screenshot.jpg"
    if not src.exists():
        return False
    im = Image.open(src)
    w, h = im.size
    # Keep the workspace: input panel, result card, controls and details.
    im.crop((0, int(h * 0.16), w, int(h * 0.60))).save(ASSETS / "app_screenshot_ui.png")
    return True


# ---------------------------------------------------------------------------
# Word helpers
# ---------------------------------------------------------------------------


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = NAVY
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.14
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), "Calibri")
    rfonts.set(qn("w:hAnsi"), "Calibri")
    rfonts.set(qn("w:cs"), "Arial")

    heading_specs = [
        ("Heading 1", 18, NAVY, 16, 8),
        ("Heading 2", 13, CYAN, 12, 5),
        ("Heading 3", 11.5, NAVY, 10, 4),
    ]
    for name, size, color, before, after in heading_specs:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    # Header and footer.
    header = section.header
    hp = header.paragraphs[0]
    hp.text = ""
    hp.paragraph_format.tab_stops.add_tab_stop(Inches(6.45), WD_TAB_ALIGNMENT.RIGHT)
    r = hp.add_run("Handwritten Arabic-Indic Digits")
    set_run_font(r, "Calibri", 8.5, color=MUTED)
    r = hp.add_run("\tProject Documentation")
    set_run_font(r, "Calibri", 8.5, color=MUTED)
    add_bottom_border(hp, color=BORDER_HEX, size=4, space=2)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("Page ")
    set_run_font(r, "Calibri", 8.5, color=MUTED)
    add_field(fp, "PAGE")
    r = fp.add_run(" of ")
    set_run_font(r, "Calibri", 8.5, color=MUTED)
    add_field(fp, "NUMPAGES")

    # Ask Word to refresh the table of contents and page fields on open.
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)

    doc.core_properties.title = "Handwritten Arabic-Indic Digits"
    doc.core_properties.author = "Zeyad Ashraf"
    doc.core_properties.subject = "Computer Vision Project — Documentation"
    doc.core_properties.keywords = (
        "Arabic-Indic digits, handwritten digit recognition, CNN, ResNet18, "
        "ensemble, segmentation, Gradio"
    )
    doc.core_properties.comments = "Generated by docs/build_documentation.py"
    return doc


def h1(doc: Document, text: str, new_page: bool = True):
    p = doc.add_heading(text, level=1)
    p.paragraph_format.page_break_before = new_page
    add_bottom_border(p, color="22D3EE", size=10, space=4)
    return p


def h2(doc: Document, text: str):
    return doc.add_heading(text, level=2)


def h3(doc: Document, text: str):
    return doc.add_heading(text, level=3)


def para(doc: Document, text: str, style: str | None = None, size: float | None = None,
         color: RGBColor | None = None, align=None, space_after: float | None = None):
    p = doc.add_paragraph(style=style)
    token_re = re.compile(r"(\*\*.+?\*\*|`.+?`)")
    for token in token_re.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            r = p.add_run(token[2:-2])
            set_run_font(r, "Calibri", size or 10.5, bold=True, color=color)
        elif token.startswith("`") and token.endswith("`"):
            r = p.add_run(token[1:-1])
            set_run_font(r, "Consolas", (size or 10.5) - 0.8, color=RGBColor(0x0F, 0x4C, 0x6E))
        else:
            r = p.add_run(token)
            set_run_font(r, "Calibri", size or 10.5, color=color)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(doc: Document, text: str):
    return para(doc, text, style="List Bullet")


def numbered(doc: Document, number: int, text: str):
    """A manually numbered paragraph.

    Word's built-in List Number style continues numbering across separate
    lists in the document, so the workflow list started at 7 instead of 1.
    Manual numbers keep every list independent.
    """
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.32)
    p.paragraph_format.first_line_indent = Inches(-0.32)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"{number}.  ")
    set_run_font(r, "Calibri", 10.5, bold=True, color=CYAN)
    token_re = re.compile(r"(\*\*.+?\*\*|`.+?`)")
    for token in token_re.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            r = p.add_run(token[2:-2])
            set_run_font(r, "Calibri", 10.5, bold=True, color=NAVY)
        elif token.startswith("`") and token.endswith("`"):
            r = p.add_run(token[1:-1])
            set_run_font(r, "Consolas", 9.7, color=RGBColor(0x0F, 0x4C, 0x6E))
        else:
            r = p.add_run(token)
            set_run_font(r, "Calibri", 10.5, color=NAVY)
    return p


def caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_run_font(r, "Calibri", 8.8, italic=True, color=MUTED)
    p.paragraph_format.space_after = Pt(12)
    return p


def figure(doc: Document, filename: str, width: float, cap: str):
    path = ASSETS / filename
    if not path.exists():
        return False
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
    caption(doc, cap)
    return True


def add_table(doc: Document, headers, rows, widths, font_size: float = 9,
              center_cols=None, header_fill: str = NAVY_HEX, zebra: bool = True):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    header = table.rows[0]
    trpr = header._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    trpr.append(tbl_header)
    for i, text in enumerate(headers):
        cell = header.cells[i]
        cell.width = Inches(widths[i])
        shade_cell(cell, header_fill)
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(text))
        set_run_font(r, "Calibri", font_size, bold=True, color=WHITE)

    for ridx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cell = cells[i]
            cell.width = Inches(widths[i])
            set_cell_margins(cell)
            if zebra and ridx % 2 == 1:
                shade_cell(cell, LIGHT_HEX)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (center_cols and i in center_cols) else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(value))
            set_run_font(r, "Calibri", font_size)

    for ridx, row in enumerate(table.rows):
        trpr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        cant.set(qn("w:val"), "true")
        trpr.append(cant)
        # Keep short tables together instead of leaving a header row alone
        # at the bottom of a page.
        if ridx < len(table.rows) - 1:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    return table


def callout(doc: Document, title: str, text: str, fill: str = PALE_CYAN_HEX,
            border: str = CYAN_HEX):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)
    cell = table.cell(0, 0)
    cell.width = Inches(6.55)
    shade_cell(cell, fill)
    set_cell_margins(cell, top=140, start=180, bottom=140, end=180)
    set_cell_border(cell, "left", border, size=24)
    p = cell.paragraphs[0]
    r = p.add_run(title)
    set_run_font(r, "Calibri", 9.5, bold=True, color=CYAN)
    p.paragraph_format.space_after = Pt(2)
    p2 = cell.add_paragraph()
    token_re = re.compile(r"(\*\*.+?\*\*|`.+?`)")
    for token in token_re.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            r = p2.add_run(token[2:-2])
            set_run_font(r, "Calibri", 9.5, bold=True, color=NAVY)
        elif token.startswith("`") and token.endswith("`"):
            r = p2.add_run(token[1:-1])
            set_run_font(r, "Consolas", 8.8, color=RGBColor(0x0F, 0x4C, 0x6E))
        else:
            r = p2.add_run(token)
            set_run_font(r, "Calibri", 9.5, color=NAVY)
    p2.paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def code_block(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.15)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F5F8FD")
    ppr.append(shd)
    pbdr = OxmlElement("w:pBdr")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "4")
        el.set(qn("w:color"), BORDER_HEX)
        pbdr.append(el)
    ppr.append(pbdr)
    r = p.add_run(text)
    set_run_font(r, "Consolas", 8.4, color=RGBColor(0x0F, 0x2A, 0x4A))
    return p


def stat_strip(doc: Document, stats):
    table = doc.add_table(rows=1, cols=len(stats))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)
    for i, (value, label) in enumerate(stats):
        cell = table.cell(0, i)
        cell.width = Inches(6.55 / len(stats))
        shade_cell(cell, LIGHT_HEX)
        set_cell_margins(cell, top=140, start=60, bottom=140, end=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(value)
        set_run_font(r, "Calibri", 17, bold=True, color=CYAN)
        p.paragraph_format.space_after = Pt(0)
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p2.add_run(label)
        set_run_font(r, "Calibri", 7.8, color=MUTED)
        p2.paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_toc(doc: Document):
    p = doc.add_paragraph()
    run = p.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    run = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    run._r.append(instr)

    run = p.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run._r.append(sep)

    run = p.add_run("The table of contents will refresh when the document is opened in Word.")
    set_run_font(run, "Calibri", 9, italic=True, color=MUTED)

    run = p.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


# ---------------------------------------------------------------------------
# Document sections
# ---------------------------------------------------------------------------


def cover(doc: Document):
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    r = p.add_run("COMPUTER VISION PROJECT   ·   2026")
    set_run_font(r, "Calibri", 9, bold=True, color=CYAN)
    rpr = r._element.get_or_add_rPr()
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:val"), "60")
    rpr.append(spacing)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("Handwritten")
    set_run_font(r, "Calibri", 54, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("Arabic-Indic Digits")
    set_run_font(r, "Calibri", 30, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(16)
    r = p.add_run(
        "An end-to-end computer vision system that reads a handwritten number "
        "from a phone photo and returns its digital value."
    )
    set_run_font(r, "Calibri", 11.5, color=MUTED)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(16)
    add_bottom_border(p, color="22D3EE", size=14, space=2)

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)
    cell = table.cell(0, 0)
    cell.width = Inches(6.4)
    shade_cell(cell, LIGHT_HEX)
    set_cell_margins(cell, top=200, start=200, bottom=200, end=200)
    set_cell_border(cell, "left", CYAN_HEX, size=30)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("٢٣٧٩")
    set_run_font(r, "Arial", 36, bold=True, color=NAVY)
    r = p.add_run("     →     ")
    set_run_font(r, "Calibri", 28, bold=True, color=CYAN)
    r = p.add_run("2379")
    set_run_font(r, "Calibri", 36, bold=True, color=NAVY)
    p2 = cell.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run("From handwriting to a recognized number")
    set_run_font(r, "Calibri", 9.5, color=MUTED)
    p2.paragraph_format.space_after = Pt(0)

    doc.add_paragraph()
    metadata = [
        ("Project", "Handwritten Arabic-Indic Digits"),
        ("Author", "Zeyad Ashraf"),
        ("Type", "Computer Vision / Deep Learning Project"),
        ("Models", "Custom CNN · ResNet18 · Probability ensemble"),
        ("Application", "Gradio web app (Python)"),
        ("Version", "1.0 · December 2026"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.autofit = False
    remove_table_borders(table)
    for label, value in metadata:
        cells = table.add_row().cells
        cells[0].width = Inches(1.25)
        cells[1].width = Inches(5.1)
        p = cells[0].paragraphs[0]
        r = p.add_run(label.upper())
        set_run_font(r, "Calibri", 8, bold=True, color=CYAN)
        p = cells[1].paragraphs[0]
        r = p.add_run(value)
        set_run_font(r, "Calibri", 9.5, color=NAVY)
        for c in cells:
            set_cell_margins(c, top=40, bottom=40, start=0, end=60)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run("Documentation · Version 1.0")
    set_run_font(r, "Calibri", 8.5, color=MUTED)


def abstract(doc: Document):
    h1(doc, "Abstract", new_page=False)
    para(
        doc,
        "Handwritten Arabic-Indic digit recognition is a challenging computer vision task. "
        "The ten glyphs share similar strokes, writing styles vary widely, and phone photos "
        "add rotation, uneven lighting, shadows, and cropped edges. This project presents "
        "an end-to-end system that reads a handwritten number from a photo and returns its "
        "Latin-digit equivalent. The pipeline combines illumination-normalized "
        "soft ink extraction, connected-component segmentation with cluster filtering and "
        "fragment merging, automatic orientation correction based on digit layout geometry, "
        "and two classifiers: a compact convolutional neural network trained from scratch and "
        "a fine-tuned ResNet18. An ensemble averages their class probabilities and is the "
        "default mode in the application."
    )
    para(
        doc,
        "The models were trained on **70,138 images**: 70,000 samples from a public CSV "
        "dataset and 138 handwritten samples extracted from a scanned PDF. A column-major "
        "storage defect in the CSV data had transposed every digit; the defect was found, "
        "the data was corrected, and both models were retrained. On the 10,520-image test "
        "split, the Custom CNN reaches **99.33%**, ResNet18 reaches **99.63%**, and the "
        "ensemble reaches **99.64%**. On a domain-shift check over all 138 handwritten PDF "
        "samples, the ensemble reaches **89.13%**, compared with 81.16% for the CNN and "
        "86.96% for ResNet18."
    )
    para(
        doc,
        "The system is packaged as an English Gradio application with upload, drag-and-drop, "
        "clipboard, and camera input. It displays the recognized number, its Arabic-Indic "
        "form, per-digit confidence, annotated bounding boxes, normalized digit crops, "
        "inference time, and the applied orientation. Real-world tests on the handwritten "
        "numbers ٢٣٧٩, ٣٦٥٤١٢, and ٢٩٨٣٥ are correct under 0°, 90°, 180°, and 270° "
        "rotations. This report documents the dataset, methodology, experiments, error "
        "analysis, limitations, and deployment."
    )
    p = doc.add_paragraph()
    r = p.add_run("Keywords: ")
    set_run_font(r, "Calibri", 9.5, bold=True, color=CYAN)
    r = p.add_run(
        "Arabic-Indic digits · handwritten digit recognition · convolutional neural network · "
        "ResNet18 · transfer learning · ensemble · image segmentation · orientation correction · "
        "Gradio"
    )
    set_run_font(r, "Calibri", 9.5, color=MUTED)

    doc.add_paragraph()
    stat_strip(doc, [
        ("70,138", "training images"),
        ("99.64%", "ensemble test accuracy"),
        ("10", "digit classes"),
        ("4", "orientations handled"),
    ])


def contents(doc: Document):
    p = doc.add_paragraph()
    r = p.add_run("Contents")
    set_run_font(r, "Calibri", 20, bold=True, color=NAVY)
    add_bottom_border(p, color="22D3EE", size=10, space=4)
    p.paragraph_format.space_after = Pt(14)
    add_toc(doc)
    p = doc.add_paragraph()
    r = p.add_run(
        "Tip: if the page numbers are blank, select the table and press F9 (Update Field) in Word."
    )
    set_run_font(r, "Calibri", 8.5, italic=True, color=MUTED)


def introduction(doc: Document):
    h1(doc, "1. Introduction", new_page=False)
    para(
        doc,
        "Arabic-Indic numerals (٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩) are used every day across the "
        "Arabic-speaking world, yet most off-the-shelf optical character recognition (OCR) "
        "systems are optimized for Latin digits. A handwritten number on a form, a receipt, "
        "a school worksheet, or a bank slip is still usually keyed in by hand. A reliable "
        "recognizer would reduce manual entry, speed up digitization, and make educational "
        "and accessibility tools more useful."
    )
    para(
        doc,
        "The problem is harder than it first appears. Several Arabic-Indic digits differ by "
        "only a stroke or a dot, writers vary in size, slant, spacing, and stroke order, and "
        "a phone photo adds perspective, shadows, uneven illumination, and rotation. A model "
        "that performs well on a clean benchmark can still fail on a real photo because the "
        "**segmentation** step, not the classifier, is the weak link."
    )

    h2(doc, "1.1 Objectives")
    for item in [
        "Build a reproducible dataset and training pipeline for ten Arabic-Indic digit classes.",
        "Design preprocessing and segmentation that work on real phone photos, not only clean 28×28 images.",
        "Train a compact CNN from scratch and a transfer-learned ResNet18, then compare them.",
        "Combine the models in an ensemble that is more reliable than either model alone.",
        "Detect and correct sideways and upside-down photos automatically, with a manual override.",
        "Deliver an English Gradio application with camera support and clear, useful feedback.",
        "Document the design, experiments, results, limitations, and future work.",
    ]:
        bullet(doc, item)

    h2(doc, "1.2 Contributions")
    para(
        doc,
        "The main contributions of the project are:"
    )
    for item in [
        "**Dataset correction:** identified a column-major storage defect that transposed every CSV digit, corrected the data, and retrained both models.",
        "**Soft-ink preprocessing:** replaced hard Otsu binarization and contrast rescaling with an illumination-normalized soft ink map that preserves faint strokes and keeps stroke weight close to the training data.",
        "**Robust segmentation:** keeps digit-sized boxes that touch the photo border, rejects huge border blobs, and merges only genuinely smaller fragments so adjacent digits are not glued together.",
        "**Geometry-based auto-orientation:** uses the arrangement of digit boxes and a confidence score to choose 0°, 90°, 180°, or 270°, with a manual Orientation control as a guaranteed override.",
        "**Ensemble application:** averages CNN and ResNet18 probabilities and exposes the result, per-digit confidence, boxes, crops, and timing in a polished Gradio interface.",
        "**Real-photo validation:** verifies the complete pipeline on handwritten numbers under all four orientations and documents the remaining failure modes.",
    ]:
        bullet(doc, item)

    h2(doc, "1.3 Scope")
    para(
        doc,
        "The system recognizes a single line of handwritten Arabic-Indic digits, from zero to "
        "nine, and returns the corresponding Latin-digit string. It does not perform arithmetic, "
        "read words, handle multiple lines, or recognize printed text. The application runs "
        "locally and can be exposed on a local network or through a Gradio share link. The "
        "interface is intentionally English-only, as required for this project."
    )

    h2(doc, "1.4 Report organization")
    para(
        doc,
        "Section 2 introduces the background. Section 3 describes the dataset and the "
        "orientation defect. Section 4 explains the system design, Section 5 the models and "
        "training protocol, and Section 6 the experiments. Section 7 describes the application; "
        "Section 8 discusses limitations and future work, and Section 9 concludes."
    )


def background(doc: Document):
    h1(doc, "2. Background")
    h2(doc, "2.1 Arabic-Indic numerals")
    para(
        doc,
        "Arabic-Indic digits are the ten symbols used in Arabic script. Their shapes are "
        "different from the Latin digits used in English, and several pairs are visually "
        "similar: ٢ and ٣ both have a flat base, ٥ and ٦ differ mainly by the direction of the "
        "loop, and ٧ and ٨ can look alike in fast handwriting. Table 1 lists the mapping used "
        "throughout the dataset and the application."
    )
    rows = [
        ("0", "٠", "dot / small circle"),
        ("1", "١", "vertical stroke"),
        ("2", "٢", "flat base with a rising stroke"),
        ("3", "٣", "two peaks above a base"),
        ("4", "٤", "open loop with a tail"),
        ("5", "٥", "heart-like loop"),
        ("6", "٦", "loop with a descending tail"),
        ("7", "٧", "V-shaped stroke"),
        ("8", "٨", "inverted V / caret"),
        ("9", "٩", "loop with a descending stroke"),
    ]
    add_table(doc, ["Label", "Arabic-Indic", "Typical shape"], rows,
              [0.9, 1.5, 4.0], font_size=9, center_cols=[0, 1])
    caption(doc, "Table 1. Label mapping between Latin and Arabic-Indic digits.")

    h2(doc, "2.2 Handwritten digit recognition")
    para(
        doc,
        "Handwritten digit recognition is a classic computer vision problem. The MNIST "
        "benchmark popularized the task and established convolutional neural networks (CNNs) "
        "as the standard approach. A CNN learns local filters that respond to edges, curves, "
        "and stroke combinations, then builds higher-level representations through alternating "
        "convolution and pooling layers. Compared with hand-crafted features, a CNN is more "
        "robust to small shifts, scale changes, and writing-style variation."
    )
    para(
        doc,
        "Arabic-Indic digits are less represented in public benchmarks. A model trained only "
        "on clean, centered 28×28 images may learn the dataset's quirks rather than the shape "
        "of the digit. Real photos introduce a domain shift: different stroke thickness, "
        "lighting, paper texture, rotation, and cropping. Data augmentation and careful "
        "preprocessing reduce this gap, but collecting real handwriting remains the most "
        "effective long-term fix."
    )

    h2(doc, "2.3 Convolutional neural networks")
    para(
        doc,
        "A convolution layer slides a small learnable kernel over the input and produces "
        "feature maps. Pooling reduces the spatial resolution and adds a small amount of "
        "translation invariance. ReLU activations introduce non-linearity, dropout reduces "
        "overfitting, and a final fully connected layer produces one logit per class. During "
        "training, the softmax of the logits is compared with the true label using "
        "cross-entropy loss, and backpropagation updates the weights."
    )

    h2(doc, "2.4 Transfer learning and ResNet18")
    para(
        doc,
        "ResNet18 is an 18-layer residual network. Its residual connections let gradients flow "
        "directly through the network, which makes deeper models easier to train. The version "
        "used here starts from ImageNet-pretrained weights, replaces the final fully connected "
        "layer with a ten-class head, and fine-tunes the network in two stages. Because the "
        "pretrained filters already encode generic edge and texture features, the model "
        "converges quickly and generalizes well on a relatively small handwriting dataset."
    )

    h2(doc, "2.5 Ensembles")
    para(
        doc,
        "An ensemble combines the predictions of several models. If the models make different "
        "errors, averaging their probabilities can reduce variance and improve accuracy. The "
        "custom CNN is small and fast but can confuse ٣ with ٥ in some writing styles; "
        "ResNet18 is larger and more accurate on real photos but slower. Averaging the two "
        "gives a strong default that keeps most of the speed of the CNN while benefiting from "
        "the ResNet's robustness."
    )


def dataset_section(doc: Document):
    h1(doc, "3. Dataset")
    h2(doc, "3.1 Sources")
    para(
        doc,
        "The project uses two complementary sources. The first is a public CSV dataset of "
        "70,000 Arabic-Indic digits: 60,000 training images and 10,000 test images, each stored "
        "as 784 pixel values. The second is a scanned PDF of handwritten digits, from which "
        "138 pages were extracted and normalized to 28×28. The PDF samples add real pen "
        "strokes, paper texture, and natural variation that the clean CSV images do not have."
    )
    rows = [
        ("CSV train images", "60,000 × 784", "28×28 grayscale, flattened"),
        ("CSV train labels", "60,000 × 1", "labels 0–9"),
        ("CSV test images", "10,000 × 784", "28×28 grayscale, flattened"),
        ("CSV test labels", "10,000 × 1", "labels 0–9"),
        ("Handwritten PDF", "138 pages", "blue ink on scanned paper"),
        ("Combined dataset", "70,138 images", "70,000 CSV + 138 PDF"),
    ]
    add_table(doc, ["File / source", "Size", "Description"], rows,
              [1.7, 1.4, 3.3], font_size=9, center_cols=[1])
    caption(doc, "Table 2. Dataset sources and sizes.")

    h2(doc, "3.2 The orientation defect")
    para(
        doc,
        "The first trained model appeared to work: it reached 99.4% on the test split. In the "
        "application, however, the handwritten number **٢٣٧٩** was confidently recognized as "
        "**8854**. The segmentation was correct and the confidence was high, so the problem "
        "was not the classifier's certainty. The cause was the data itself."
    )
    para(
        doc,
        "The Kaggle CSV stores each 28×28 image in column-major (MATLAB) order. The preparation "
        "script stacked the raw rows, and the dataset loader later applied a row-major "
        "`reshape(28, 28)`. The result was a transpose of every CSV digit. The model learned to "
        "recognize **sideways** digits, and because the test set was stored the same way, the "
        "reported accuracy stayed high. The PDF samples and real photos were upright, so they "
        "were out of distribution."
    )
    rows = [
        ("Old model on the stored (transposed) test set", "99.4%"),
        ("Old model on the same test set, transposed back to upright", "23.3%"),
        ("Old model on the app crops", "[8, 8, 5, 4]"),
        ("Old model on the same crops after transposing them", "[2, 3, 7, 9], confidence ≈ 1.0"),
    ]
    add_table(doc, ["Check", "Result"], rows, [4.4, 2.0], font_size=9)
    caption(doc, "Table 3. Evidence that the CSV data was stored in column-major order.")
    para(
        doc,
        "The fix is a single transpose applied only to the CSV-sourced samples; the PDF samples "
        "were already upright. Both models were then retrained on the corrected dataset. The "
        "same image now produces **2379** with full confidence."
    )
    code_block(
        doc,
        "# Correct a CSV image stored in column-major order\n"
        "X = X.reshape(-1, 28, 28).transpose(0, 2, 1).reshape(-1, 784)\n\n"
        "# Or run the prepared fix on an existing split\n"
        "python scripts/fix_dataset_orientation.py"
    )
    callout(
        doc,
        "Lesson learned",
        "A high test score is only meaningful if the training and test data share the same "
        "representation. Visualizing samples and testing on an independent source (the PDF "
        "and real photos) exposed a bug that the benchmark could not reveal.",
    )

    h2(doc, "3.3 Splits and class balance")
    para(
        doc,
        "The combined dataset was split with a reproducible stratified 70 / 15 / 15 strategy "
        "(random seed 42). Handwritten samples were split per class so that each class appears "
        "in train, validation, and test whenever possible. Table 4 summarizes the split."
    )
    rows = [
        ("Train", "49,098", "49,000", "98"),
        ("Validation", "10,520", "10,500", "20"),
        ("Test", "10,520", "10,500", "20"),
        ("Total", "70,138", "70,000", "138"),
    ]
    add_table(doc, ["Split", "Total", "CSV", "Handwritten PDF"], rows,
              [1.5, 1.3, 1.3, 1.8], font_size=9, center_cols=[1, 2, 3])
    caption(doc, "Table 4. Train / validation / test split.")
    para(
        doc,
        "The CSV data is almost perfectly balanced: each class has about 7,000 images. The "
        "handwritten PDF data is much smaller and uneven. Class 7 has 28 samples, class 6 has "
        "22, and class 0 has none because the PDF pages contain larger digits and the zero is "
        "usually a small dot. The CSV data still provides 7,000 zero images. Figure 1 shows a "
        "sample of each class from both sources, and Figure 2 shows the distribution on two "
        "scales so that the PDF imbalance is visible."
    )
    figure(doc, "dataset_samples.png", 6.5,
           "Figure 1. Sample digits from the training split. Top row: CSV. Bottom row: handwritten PDF. Class 0 has no PDF sample.")
    figure(doc, "class_distribution.png", 6.5,
           "Figure 2. Class distribution. Left: total images per class. Right: handwritten PDF samples per class.")

    h2(doc, "3.4 Data quality")
    para(
        doc,
        "The PDF pages 139–142 are phone screenshots and were excluded. Page 91 was excluded "
        "because it contains a photo/table texture in addition to a very faint digit. Every "
        "remaining label was reviewed visually. The handwritten samples are stored separately "
        "in `data/processed/handwritten/` so that the extraction can be audited and regenerated."
    )


def methodology(doc: Document):
    h1(doc, "4. System Design and Methodology")
    h2(doc, "4.1 Overview")
    para(
        doc,
        "The application follows a six-stage pipeline: capture, preprocess, segment, normalize, "
        "classify, and present. Figure 3 shows the flow. The design keeps the classifier "
        "independent of the image source: the same 28×28 normalized digit crops are produced "
        "whether the input comes from a file, the clipboard, or a camera."
    )
    figure(doc, "pipeline_diagram.png", 6.5,
           "Figure 3. End-to-end recognition pipeline.")

    h2(doc, "4.2 Input handling")
    para(
        doc,
        "Gradio provides the image as a NumPy array. RGB and RGBA inputs are converted to "
        "grayscale with OpenCV. The camera source requests the rear camera "
        "(`facingMode: environment`) and disables mirroring, which is more natural for capturing "
        "a page. The app accepts upload, drag-and-drop, clipboard paste, and webcam capture."
    )

    h2(doc, "4.3 Preprocessing: from photo to soft ink")
    para(
        doc,
        "A phone photo is never uniformly lit. The preprocessing step first applies a small "
        "3×3 Gaussian blur to suppress sensor noise. It then estimates the paper background "
        "with a morphological closing using an ellipse whose size scales with the image, and "
        "divides the grayscale image by that background. This flattens shadows and vignetting "
        "while preserving the pen strokes."
    )
    para(
        doc,
        "The ink map is defined as `255 - normalized`. A low threshold (10) removes almost "
        "nothing, so faint strokes survive. The classifier receives this **soft** map, not a "
        "hard binary image. This was a deliberate change: Otsu thresholding followed by "
        "contrast rescaling made thin pen strokes look much heavier than the training data and "
        "destroyed accuracy on phone photos. Keeping the soft intensities and disabling "
        "rescaling brought the inference distribution closer to the training distribution."
    )
    code_block(
        doc,
        "def prepare_ink(gray, low=10):\n"
        "    gray = cv2.GaussianBlur(gray, (3, 3), 0)\n"
        "    norm = normalize_illumination(gray)\n"
        "    ink = cv2.subtract(255, norm)\n"
        "    ink[ink < low] = 0\n"
        "    return ink"
    )

    h2(doc, "4.4 Segmentation")
    para(
        doc,
        "Segmentation is the most consequential part of the pipeline. The goal is to find one "
        "box per digit, even when the photo is cropped, the digits are close together, or the "
        "page contains extra marks. The implementation uses the following steps."
    )
    for number, item in enumerate([
        "**Ink mask:** threshold the soft ink map at 22 and apply a 3×3 morphological close to connect broken strokes.",
        "**Connected components:** compute the bounding box and area of every component; discard components smaller than `max(25, 0.02% of the image)`.",
        "**Border filtering:** reject long, thin paper edges and photo borders. Digit-sized boxes that only graze the frame are kept, because a slightly cropped digit is still recognizable.",
        "**Main cluster:** build a graph of boxes whose edge-to-edge gap is within one box dimension, then keep the largest connected group. This removes isolated marks from a table, a finger, or paper texture.",
        "**Fragment merging:** merge a box into a neighbor only when its area is less than 35% of the neighbor's area and the boxes overlap or are very close. Two similar-sized digits are never merged.",
        "**Ordering and cropping:** sort boxes left to right, add a 12% margin, and pass each crop to normalization.",
    ], 1):
        numbered(doc, number, item)
    para(
        doc,
        "Earlier versions failed in two instructive ways. First, every box that touched the "
        "photo border was discarded, so a number whose first and last digits were slightly "
        "cropped lost those digits: **٢٩٨٣٥** became **983**. Second, two adjacent digits of "
        "similar size were merged into one wide box, so **٢٣٧٩** was read as **2379** only "
        "after the merge rule was tightened. Both fixes are now covered by the real-photo tests."
    )
    figure(doc, "real_photo_result.png", 6.3,
           "Figure 4. Real phone photo recognized as 29835. The first and last digits touch the photo edges, and the system keeps them.")

    h2(doc, "4.5 Normalization")
    para(
        doc,
        "Each digit crop is tightly bounded to its ink, placed on a square canvas, padded by "
        "15% of the digit size, and resized to 28×28 with area interpolation. The result is "
        "divided by 255. The tight crop removes differences in position and scale; the padding "
        "keeps the digit away from the border, matching the centered training images. Contrast "
        "rescaling is intentionally disabled, as explained in Section 4.3."
    )

    h2(doc, "4.6 Automatic orientation")
    para(
        doc,
        "A photo can be upright, upside down, or sideways. Rather than training a separate "
        "orientation classifier, the system uses the geometry of the detected digit boxes. A "
        "normal number is a horizontal row: the centers of the boxes have a much larger "
        "horizontal spread than vertical spread. A sideways photo becomes a vertical stack. "
        "This signal is robust and needs no extra model."
    )
    rows = [
        ("Horizontal layout", "Test 0° and 180°", "Accept 180° only if the summed log-confidence improves by at least 0.20 per digit."),
        ("Vertical layout", "Test 90° and 270°", "Accept the rotation that restores a horizontal layout with any confidence improvement."),
        ("Ambiguous layout", "Weak aspect-ratio hint", "Try 90°/270° only when the median box aspect is below 0.9; require a 0.20-per-digit gain."),
        ("Single digit", "No auto-rotation", "A lone 6 and 9 are genuinely ambiguous under 180°; the manual control handles it."),
        ("Manual override", "Force 0/90/180/270", "The UI applies the chosen rotation before recognition, bypassing the heuristic."),
    ]
    add_table(doc, ["Detected layout", "Action", "Decision rule"], rows,
              [1.55, 1.45, 3.4], font_size=8.8)
    caption(doc, "Table 5. Automatic orientation logic.")
    para(
        doc,
        "The confidence score is the sum of the log-probabilities of the chosen classes, not "
        "their average. Summing makes the score stricter for longer numbers: a six-digit "
        "number needs stronger evidence than a two-digit number. The manual **Orientation** "
        "dropdown is always available, and the result card shows whether the image was "
        "auto-rotated or manually rotated."
    )

    h2(doc, "4.7 Classification and presentation")
    para(
        doc,
        "The normalized digits are stacked into a batch and passed to the selected model. The "
        "model returns a probability vector for each digit; the predicted class is the argmax "
        "and the confidence is the maximum probability. The application concatenates the "
        "digits, converts them to Arabic-Indic for display, and renders the annotated image, "
        "digit crops, per-digit confidence chips, average confidence, inference time, model "
        "name, and orientation."
    )


def models_section(doc: Document):
    h1(doc, "5. Models and Training")
    h2(doc, "5.1 Custom CNN")
    para(
        doc,
        "The custom CNN is deliberately small. It has two convolution layers (28 and 64 "
        "filters, 3×3 kernels), each followed by ReLU and 2×2 max pooling. The resulting "
        "64×7×7 feature map is flattened to 3,136 values, passed through a 128-unit fully "
        "connected layer with dropout 0.3, and projected to ten classes. The model has "
        "**419,298 parameters** and occupies **1.68 MB**."
    )
    rows = [
        ("Input", "28×28×1", "—", "0"),
        ("Conv 3×3, 28 filters + ReLU", "28×28×28", "280", "280"),
        ("MaxPool 2×2", "14×14×28", "0", "280"),
        ("Conv 3×3, 64 filters + ReLU", "14×14×64", "16,192", "16,472"),
        ("MaxPool 2×2", "7×7×64", "0", "16,472"),
        ("Flatten", "3,136", "0", "16,472"),
        ("FC 128 + ReLU + Dropout 0.3", "128", "401,536", "418,008"),
        ("FC 10", "10", "1,290", "419,298"),
    ]
    add_table(doc, ["Layer", "Output shape", "Parameters", "Cumulative"], rows,
              [2.6, 1.4, 1.2, 1.2], font_size=8.8, center_cols=[1, 2, 3])
    caption(doc, "Table 6. Custom CNN architecture. Total: 419,298 parameters.")

    h2(doc, "5.2 ResNet18")
    para(
        doc,
        "ResNet18 starts from ImageNet weights. The 28×28 grayscale crop is resized to 224×224 "
        "with bilinear interpolation, replicated to three channels, and normalized with the "
        "ImageNet mean and standard deviation. The final fully connected layer is replaced "
        "with a 512→10 layer. Training uses two stages: first the backbone is frozen and only "
        "the new head is trained for 4 epochs at 1e-3; then `layer4` and the head are "
        "unfrozen and trained for 8 epochs at 1e-4. The checkpoint with the best validation "
        "accuracy is kept. The resulting model is **44.81 MB**."
    )

    h2(doc, "5.3 Ensemble")
    para(
        doc,
        "The Auto mode averages the class probabilities of the two models with equal weights "
        "(0.5 / 0.5). The ensemble is not a third trained network; it reuses the two "
        "checkpoints and adds a small amount of computation. On the test split it reaches "
        "**99.64%**, slightly above ResNet18 alone, and on the handwritten PDF check it "
        "reaches **89.13%**, above both individual models. The application exposes the "
        "individual models as well, so the user can compare them."
    )

    h2(doc, "5.4 Training protocol")
    rows = [
        ("Framework", "PyTorch 2.12 + torchvision 0.27"),
        ("Optimizer", "Adam"),
        ("Loss", "Cross-entropy"),
        ("Batch size", "128 (CNN) · 32 (ResNet18)"),
        ("Epochs", "15 (CNN) · 4 + 8 (ResNet18, two stages)"),
        ("Learning rate", "1e-3 (CNN, ResNet head) · 1e-4 (ResNet fine-tuning)"),
        ("Augmentation", "Random affine (8°, ±8% translation, 0.88–1.12 scale, 4° shear) + 25% Gaussian blur"),
        ("Seed", "42"),
        ("Hardware", "NVIDIA GeForce RTX 2050, 4 GB"),
        ("Training time", "52.9 s (CNN) · 1,345.2 s (ResNet18)"),
    ]
    add_table(doc, ["Setting", "Value"], rows, [1.5, 5.0], font_size=8.8)
    caption(doc, "Table 7. Training configuration.")
    para(
        doc,
        "Augmentation is intentionally light. Large rotations would conflict with the "
        "orientation logic, and aggressive contrast changes would undo the careful soft-ink "
        "normalization. Small affine transforms and occasional blur are enough to make the "
        "model less sensitive to real-photo scale, position, and stroke width."
    )
    figure(doc, "training_curves.png", 6.5,
           "Figure 5. Training and validation curves. The purple marker is the best validation epoch.")


def evaluation(doc: Document):
    h1(doc, "6. Evaluation")
    h2(doc, "6.1 Protocol and metrics")
    para(
        doc,
        "The main evaluation uses the 10,520-image test split. Accuracy is the fraction of "
        "correct digits; per-class accuracy shows which classes are difficult; the confusion "
        "matrix shows which classes are confused with each other. Model size and inference "
        "time are measured on the same machine. A separate domain-shift check uses all 138 "
        "handwritten PDF samples, and a real-photo check uses three handwritten numbers under "
        "four rotations."
    )

    h2(doc, "6.2 Main results")
    cnn = load_json(REPORTS / "eval_results.json")["custom_cnn"]
    res = load_json(REPORTS / "eval_results.json")["resnet18"]
    ens = load_json(REPORTS / "eval_ensemble.json")
    rows = [
        ("Custom CNN", pct(cnn["test_acc"]), f"{cnn['test_loss']:.4f}",
         f"{cnn['model_size_mb']:.2f} MB", f"{cnn['inference_ms_digit']:.2f} ms"),
        ("ResNet18", pct(res["test_acc"]), f"{res['test_loss']:.4f}",
         f"{res['model_size_mb']:.2f} MB", f"{res['inference_ms_digit']:.2f} ms"),
        ("Auto ensemble", pct(ens["test_acc"]), "—",
         f"{ens['model_size_mb']:.2f} MB", f"{ens['inference_ms_digit']:.2f} ms"),
    ]
    add_table(doc, ["Model", "Test accuracy", "Test loss", "Size", "Inference / digit"], rows,
              [1.5, 1.3, 1.1, 1.2, 1.5], font_size=9, center_cols=[1, 2, 3, 4])
    caption(doc, "Table 8. Main test results on 10,520 images. Inference is model-only on an RTX 2050.")
    para(
        doc,
        "The ensemble is the best model on the main test set, but the margin over ResNet18 is "
        "small because the CSV test data is clean and both models are already near the ceiling. "
        "The more important difference appears on real handwriting and rotated photos, where "
        "the ensemble is more stable. The end-to-end application takes about **10–12 ms** for "
        "a five-digit photo on the same GPU, including preprocessing and segmentation."
    )

    h2(doc, "6.3 Per-class accuracy")
    rows = []
    for c in range(10):
        rows.append((
            f"{c} · {ARABIC[c]}",
            pct(cnn["per_class_acc"][c]),
            pct(res["per_class_acc"][c]),
            pct(ens["per_class_acc"][c]),
        ))
    add_table(doc, ["Class", "Custom CNN", "ResNet18", "Ensemble"], rows,
              [1.3, 1.5, 1.5, 1.5], font_size=9, center_cols=[1, 2, 3])
    caption(doc, "Table 9. Per-class test accuracy.")
    para(
        doc,
        "Class 5 is the weakest class for the CNN (98.67%) and the ensemble (99.33%). This "
        "matches the real-photo observation: ٥ can be written with a closed loop that resembles "
        "٦ or with a shape that resembles ٣. ResNet18 handles class 5 better (99.52%), which is "
        "one reason the ensemble is more reliable."
    )

    h2(doc, "6.4 Confusion matrices")
    para(
        doc,
        "Figures 6 and 7 show the confusion matrices for the two individual models. Most "
        "errors are concentrated on the diagonal; the off-diagonal cells are small and involve "
        "visually similar pairs. Figure 8 shows the ensemble, which reduces several of the "
        "remaining off-diagonal counts."
    )
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(table)
    for i, (name, cap) in enumerate([
        ("confusion_custom_cnn.png", "Figure 6. Custom CNN confusion matrix."),
        ("confusion_resnet18.png", "Figure 7. ResNet18 confusion matrix."),
    ]):
        cell = table.cell(0, i)
        cell.width = Inches(3.2)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(ASSETS / name), width=Inches(3.0))
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p2.add_run(cap)
        set_run_font(r, "Calibri", 8.3, italic=True, color=MUTED)
        p2.paragraph_format.space_after = Pt(4)
    figure(doc, "confusion_ensemble.png", 4.7,
           "Figure 8. Auto ensemble confusion matrix.")

    h2(doc, "6.5 Domain-shift check")
    hand = load_json(REPORTS / "eval_handwritten.json")
    rows = [
        ("Custom CNN", pct(hand["custom_cnn"]["accuracy"]), pct(cnn["acc_by_source"]["1"])),
        ("ResNet18", pct(hand["resnet18"]["accuracy"]), pct(res["acc_by_source"]["1"])),
        ("Auto ensemble", pct(hand["ensemble"]["accuracy"]), pct(ens["acc_by_source"]["1"])),
    ]
    add_table(doc, ["Model", "All 138 PDF samples", "20 PDF samples in test split"], rows,
              [1.8, 2.2, 2.4], font_size=9, center_cols=[1, 2])
    caption(doc, "Table 10. Handwritten PDF accuracy. The all-138 check includes training samples; the 20-sample column is the clean holdout.")
    para(
        doc,
        "The all-138 check is a measure of domain adaptation, not clean generalization: 118 of "
        "the 138 samples were seen during training or validation. The clean holdout is the 20 "
        "PDF samples in the test split, and 20 samples are too few to estimate accuracy "
        "precisely. The gap between the CSV test accuracy (above 99%) and the PDF accuracy "
        "(81–89%) is the domain shift: clean, centered CSV digits are easier than real pen "
        "strokes on scanned paper. The ensemble gives the best result on both measures."
    )

    h2(doc, "6.6 Rotation robustness")
    para(
        doc,
        "The three handwritten photos were rotated by 0°, 90°, 180°, and 270° before "
        "recognition. Table 11 reports the Auto ensemble result and the correction angle "
        "chosen by the orientation stage. Every case is correct."
    )
    rows = [
        ("2379", "2379 (0°)", "2379 (270°)", "2379 (180°)", "2379 (90°)"),
        ("365412", "365412 (0°)", "365412 (270°)", "365412 (180°)", "365412 (90°)"),
        ("29835", "29835 (0°)", "29835 (270°)", "29835 (180°)", "29835 (90°)"),
    ]
    add_table(doc, ["Expected", "Input 0°", "Input 90° CW", "Input 180°", "Input 270° CCW"], rows,
              [1.1, 1.35, 1.4, 1.35, 1.4], font_size=8.8, center_cols=[1, 2, 3, 4])
    caption(doc, "Table 11. Auto ensemble recognition under four input rotations. The angle in parentheses is the correction applied.")
    figure(doc, "rotation_demo.png", 6.5,
           "Figure 9. The 2379 photo under four input rotations. The orientation stage restores the upright layout before classification.")

    h2(doc, "6.7 Model comparison on real photos")
    para(
        doc,
        "Table 12 compares the individual models on the three real handwritten photos. The "
        "CNN is correct on the clean 2379 photo but misreads the more challenging 365412 and "
        "29835 photos. ResNet18 is correct on all three. The ensemble follows ResNet18 on these "
        "cases while keeping the CNN's speed advantage in the default mode."
    )
    rows = [
        ("2379", "2379", "2379", "2379"),
        ("365412", "395417", "365412", "365412"),
        ("29835", "29872", "29835", "29835"),
    ]
    add_table(doc, ["Photo", "Custom CNN", "ResNet18", "Auto ensemble"], rows,
              [1.4, 1.6, 1.6, 1.6], font_size=9, center_cols=[1, 2, 3])
    caption(doc, "Table 12. Real-photo predictions for the three test images.")
    para(
        doc,
        "The CNN's errors are not random: it confuses ٣ with ٥ and ٦ with ٥ in this writer's "
        "hand. The ResNet's deeper features and ImageNet pretraining make it more robust to "
        "these shape variations. The ensemble inherits that robustness without giving up the "
        "option to run the compact model when speed matters."
    )

    h2(doc, "6.8 Error analysis")
    para(
        doc,
        "Most remaining errors fall into four categories:"
    )
    for item in [
        "**Similar glyphs:** ٣/٥ and ٦/٥ are the most common confusions, especially when the writer closes or opens a loop differently.",
        "**Segmentation:** a broken stroke, a dot, or a tightly spaced pair can produce an extra box or merge two digits. The current merge rule is conservative, which favors separate digits but can still fail on unusual spacing.",
        "**Cropping:** if a digit is cut by the photo edge, the missing stroke changes its shape. The border rescue keeps digit-sized boxes, but it cannot recover pixels that were never captured.",
        "**Domain shift:** clean CSV digits and real pen strokes differ in stroke weight, contrast, and texture. The soft-ink preprocessing and light augmentation reduce the gap but do not eliminate it.",
    ]:
        bullet(doc, item)
    para(
        doc,
        "The 29835 photo is a good example. The first and last digits touch the left and right "
        "edges, and the average confidence is 65%. The prediction is correct, but the low "
        "confidence on ٣ (40%) and ٥ (51%) is a useful signal that the writer's shapes are "
        "ambiguous. A production system could flag such results for human review instead of "
        "silently accepting them."
    )


def application(doc: Document):
    h1(doc, "7. The Application")
    h2(doc, "7.1 Features")
    for item in [
        "English-only interface with a dark, high-contrast theme and a responsive two-panel layout.",
        "Upload, drag-and-drop, clipboard paste, and direct camera capture (rear camera by default).",
        "Model selector: **Auto** (CNN + ResNet18), **Custom CNN**, or **ResNet18**.",
        "Orientation selector: **Auto**, 0° upright, 90° CW, 180°, and 90° CCW.",
        "Result card with the recognized number, its Arabic-Indic form, average confidence, and per-digit confidence chips.",
        "Annotated image with a green box around every detected digit, plus a gallery of normalized digit crops.",
        "Details panel with digit count, inference time, model name, average confidence, and the applied orientation.",
        "Clear button that resets the image, orientation, result, annotated image, crops, and details.",
    ]:
        bullet(doc, item)

    h2(doc, "7.2 Interface")
    if crop_app_screenshot():
        figure(doc, "app_screenshot_ui.png", 5.6,
               "Figure 10. The Gradio workspace with a real photo recognized as 29835. The result card, annotated image, and details panel update automatically.")
    para(
        doc,
        "The interface is organized around a simple question: what did the system read, and "
        "why? The large result number is the primary answer. The Arabic-Indic line confirms "
        "the mapping. The confidence chips show which digits are strong and which are "
        "uncertain. The annotated image and crops make segmentation failures visible, and the "
        "details panel exposes the model, timing, and orientation. This transparency is "
        "important: a single accuracy number hides the difference between a confident correct "
        "answer and a lucky guess."
    )

    h2(doc, "7.3 Workflow")
    for number, item in enumerate([
        "Open the app at `http://127.0.0.1:7860` (or the share URL).",
        "Upload a photo, drag one onto the image panel, paste from the clipboard, or press **Camera** and take a picture.",
        "Choose a model. **Auto** is recommended; **Custom CNN** is faster, and **ResNet18** is the strongest single model.",
        "Leave **Orientation** on **Auto** for normal photos. If the result is wrong because the photo is sideways or upside down, choose the matching manual rotation.",
        "Press **Recognize number**. The result card, annotated image, crops, and details update automatically.",
        "Use **Clear** to reset the workspace for the next photo.",
    ], 1):
        numbered(doc, number, item)

    h2(doc, "7.4 Configuration")
    rows = [
        ("APP_PORT", "7860", "Port to listen on."),
        ("APP_HOST", "127.0.0.1", "Bind address. Use 0.0.0.0 for a local network."),
        ("APP_SHARE", "0", "Set to 1 to create a public HTTPS Gradio link."),
        ("APP_INBROWSER", "1", "Set to 0 to stop the app from opening a browser tab."),
    ]
    add_table(doc, ["Variable", "Default", "Meaning"], rows,
              [1.35, 1.1, 4.0], font_size=8.8)
    caption(doc, "Table 13. Application environment variables.")
    para(
        doc,
        "Browsers only allow camera access on `localhost` or HTTPS. To use the camera from a "
        "phone on the same network, bind to `0.0.0.0` and use a share link, or serve the app "
        "behind HTTPS. The app loads both checkpoints once at startup and warms them up with a "
        "dummy batch so that the first real request is not delayed by CUDA initialization."
    )

    h2(doc, "7.5 Error handling")
    para(
        doc,
        "If no image is provided, the app shows a friendly placeholder instead of an error. If "
        "no digits are found, it explains that the photo may be blurry, poorly lit, or missing "
        "the number, and suggests retaking it. If the model is unsure, the per-digit confidence "
        "makes that visible. If the image is rotated, the result card states whether the "
        "rotation was automatic or manual. These small details turn a model demo into a usable "
        "tool."
    )


def discussion(doc: Document):
    h1(doc, "8. Discussion")
    h2(doc, "8.1 What worked")
    para(
        doc,
        "The biggest gains came from fixing the data rather than adding model capacity. "
        "Correcting the CSV orientation turned a model that looked accurate but failed on "
        "real photos into one that reads 2379 correctly. Replacing hard binarization with a "
        "soft ink map and per-digit normalization made phone photos look much more like the "
        "training distribution. Fixing the segmentation merge rule and the border handling "
        "recovered the first and last digits of cropped numbers. The ensemble added a final "
        "layer of robustness on the cases where the CNN and ResNet disagree."
    )

    h2(doc, "8.2 Challenges")
    for item in [
        "**The orientation bug was invisible on the benchmark.** Train and test shared the same transposed representation, so accuracy stayed high. Only an independent source exposed the problem.",
        "**Segmentation dominated real-photo errors.** The classifier was often correct once it received a clean digit crop; the hard part was producing that crop.",
        "**Border cropping is common in phone photos.** The first and last digits are often partially outside the frame. Keeping digit-sized border boxes helped, but a wider capture margin is still the best fix.",
        "**The handwritten PDF data is small and uneven.** Class 0 is absent, and some classes have only a handful of samples. The CSV data carries most of the training signal.",
        "**Confidence is not calibrated.** A 65% average confidence can still be correct, and a 99% confidence can still be wrong. The per-digit chips are useful for inspection but should not be treated as a formal probability.",
    ]:
        bullet(doc, item)

    h2(doc, "8.3 Limitations")
    for item in [
        "Single-line numbers only; multiple lines and mixed text are not supported.",
        "Ten digit classes; no arithmetic, punctuation, or Arabic words.",
        "The PDF data has no zero samples, so zero relies entirely on the CSV data.",
        "Only 138 real handwritten samples are available, and the clean test holdout is 20 samples.",
        "The orientation heuristic can fail on very short numbers, unusual layouts, or a lone 6/9; the manual override is the fallback.",
        "The ensemble weights are fixed at 0.5/0.5 and were not tuned on a separate validation set.",
        "The app runs on Python and PyTorch; a mobile or edge deployment would need export and optimization.",
    ]:
        bullet(doc, item)

    h2(doc, "8.4 Future work")
    for item in [
        "Collect more real phone photos, especially zeros and difficult ٣/٥ and ٦/٥ pairs, and add them to training.",
        "Add perspective, shadow, paper-texture, and motion-blur augmentation to close the domain gap further.",
        "Train a sequence model (CRNN with CTC) that uses context across digits and handles variable spacing.",
        "Calibrate confidence with temperature scaling and add a “needs review” threshold for low-confidence results.",
        "Replace the geometry heuristic with a small orientation classifier trained on rotated crops.",
        "Export the models to ONNX or TFLite for mobile and edge deployment.",
        "Add a correction/feedback button that logs errors for active learning.",
        "Support multi-line numbers and Arabic words, and add accessibility improvements.",
    ]:
        bullet(doc, item)


def conclusion(doc: Document):
    h1(doc, "9. Conclusion")
    para(
        doc,
        "This project shows that a careful, end-to-end computer vision pipeline can read handwritten "
        "Arabic-Indic numbers from real phone photos. The project combined a corrected 70,138-"
        "image dataset, illumination-normalized soft ink preprocessing, robust connected-"
        "component segmentation, geometry-based orientation correction, a compact CNN, a "
        "fine-tuned ResNet18, and a probability ensemble. On the main test split the ensemble "
        "reaches **99.64%**; on a domain-shift check over handwritten PDF samples it reaches "
        "**89.13%**. The complete application recognizes ٢٣٧٩, ٣٦٥٤١٢, and ٢٩٨٣٥ correctly "
        "under 0°, 90°, 180°, and 270° rotations."
    )
    para(
        doc,
        "The most valuable lesson is that data quality and segmentation matter as much as "
        "model architecture. A high benchmark score can hide a representation bug, and a "
        "strong classifier cannot recover a digit that was never segmented. The project's "
        "documentation, reproducible scripts, and transparent UI make these lessons easy to "
        "inspect and build on."
    )
    para(doc, "The project leaves four practical takeaways:")
    for item in [
        "**Verify the data representation, not only the accuracy.** A transposed dataset can produce a high score and a broken product.",
        "**Invest in segmentation.** A strong classifier cannot compensate for a missing, merged, or badly cropped digit.",
        "**Use an independent validation source.** The handwritten PDF and real photos exposed failures that the CSV test set could not.",
        "**Make uncertainty visible.** Per-digit confidence and annotated boxes help users understand when a result needs a second look.",
    ]:
        bullet(doc, item)


def references(doc: Document):
    h1(doc, "References")
    refs = [
        "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278–2324.",
        "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778.",
        "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In CVPR, 248–255.",
        "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In International Conference on Learning Representations (ICLR).",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.",
        "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems (NeurIPS), 32.",
        "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.",
        "Gradio. (2026). Gradio documentation. https://www.gradio.app/docs",
        "Arabic Handwritten Digits Dataset. Kaggle. The raw CSV files are included in data/raw/.",
        "El-Sawy, A., Loey, M., & Hazem, E. B. (2016). Arabic handwritten characters recognition using convolutional neural network. WSEAS Transactions on Computer Research, 4, 11–19.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(f"[{i}]  ")
        set_run_font(r, "Calibri", 9.5, bold=True, color=CYAN)
        r = p.add_run(ref)
        set_run_font(r, "Calibri", 9.5)


def appendices(doc: Document):
    h1(doc, "Appendix A — Project Structure")
    code_block(
        doc,
        "handwritten-arabic-indic-digits/\n"
        "├── app/\n"
        "│   └── app.py                 # Gradio application\n"
        "├── data/\n"
        "│   ├── raw/                   # original CSV + PDF (Git LFS)\n"
        "│   └── processed/             # train / val / test splits\n"
        "├── docs/\n"
        "│   ├── assets/                # report figures\n"
        "│   ├── build_documentation.py # regenerates this document\n"
        "│   └── Handwritten_Arabic_Indic_Digits_Documentation.docx\n"
        "├── reports/                   # metrics, histories, confusion matrices\n"
        "├── saved_models/              # custom_cnn.pt, resnet18.pt\n"
        "├── scripts/                   # dataset preparation and fixes\n"
        "├── src/\n"
        "│   ├── dataset.py\n"
        "│   ├── evaluate.py\n"
        "│   ├── pipeline.py\n"
        "│   ├── preprocessing.py\n"
        "│   ├── segmentation.py\n"
        "│   ├── train.py\n"
        "│   └── models/\n"
        "│       ├── custom_cnn.py\n"
        "│       ├── ensemble.py\n"
        "│       └── resnet_wrapper.py\n"
        "├── README.md\n"
        "└── requirements.txt"
    )

    h1(doc, "Appendix B — Running the Project", new_page=False)
    code_block(
        doc,
        "# 1. Install dependencies\n"
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate        # Windows\n"
        "pip install -r requirements.txt\n\n"
        "# 2. Run the application\n"
        "python app/app.py\n\n"
        "# 3. Open the app\n"
        "http://127.0.0.1:7860\n\n"
        "# 4. Rebuild this document\n"
        "pip install python-docx matplotlib pillow\n"
        "python docs/build_documentation.py"
    )
    para(
        doc,
        "The app loads the checkpoints from `saved_models/`. If a checkpoint is missing, that "
        "model is hidden from the selector; the app exits only if no model can be loaded. The "
        "dataset preparation and evaluation scripts are documented in the README and in "
        "`data/processed/README.md`."
    )

    h1(doc, "Appendix C — Environment", new_page=False)
    rows = [
        ("Operating system", "Windows 11"),
        ("Python", "3.11"),
        ("PyTorch", "2.12.0 + cu126"),
        ("torchvision", "0.27.0 + cu126"),
        ("OpenCV", "5.0.0"),
        ("NumPy", "2.4.6"),
        ("Gradio", "6.33.0"),
        ("python-docx", "1.2.0"),
        ("Matplotlib", "3.10.8"),
        ("GPU", "NVIDIA GeForce RTX 2050, 4 GB"),
        ("CUDA driver", "577.05"),
    ]
    add_table(doc, ["Component", "Version"], rows, [2.2, 4.3], font_size=9)
    caption(doc, "Table 14. Software and hardware environment.")

    h1(doc, "Appendix D — Reproducibility Notes", new_page=False)
    for item in [
        "The split uses random seed 42 and a stratified 70 / 15 / 15 strategy.",
        "The CSV orientation fix is applied only to `source == 0`; the PDF samples are already upright.",
        "The Custom CNN is trained for 15 epochs; ResNet18 uses 4 head-only epochs followed by 8 fine-tuning epochs.",
        "The best validation checkpoint is saved for each model.",
        "Evaluation scripts write `reports/eval_results.json`, `reports/eval_ensemble.json`, and `reports/eval_handwritten.json`.",
        "The documentation script regenerates the figures from the processed data, histories, and saved models before writing the Word file.",
    ]:
        bullet(doc, item)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)

    print("Generating figures...")
    figure_dataset_samples()
    figure_class_distribution()
    figure_training_curves()
    figure_pipeline()
    figure_cnn_architecture()

    for name in ("confusion_custom_cnn.png", "confusion_resnet18.png", "confusion_ensemble.png"):
        src = REPORTS / name
        if src.exists():
            shutil.copy2(src, ASSETS / name)

    try:
        cnn, res, ens = _load_models()
        print("Models loaded; generating real-photo figures...")
        figure_rotation_demo(ens)
        figure_real_photo(ens)
    except Exception as exc:  # pragma: no cover - documentation should still build
        print(f"Warning: could not generate model-based figures: {exc}")

    crop_app_screenshot()

    print("Writing Word document...")
    doc = setup_document()
    cover(doc)
    doc.add_page_break()
    abstract(doc)
    doc.add_page_break()
    contents(doc)
    doc.add_page_break()

    introduction(doc)
    background(doc)
    dataset_section(doc)
    methodology(doc)
    models_section(doc)
    evaluation(doc)
    application(doc)
    discussion(doc)
    conclusion(doc)
    references(doc)
    appendices(doc)

    doc.save(OUT)
    print(f"Saved {OUT}")
    print(f"Size: {OUT.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
