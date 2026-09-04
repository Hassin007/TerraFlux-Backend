"""
Unified High-Fidelity Scientific Frame Engine for TerraFlux Figures and Maps.

Renders:
  - Top Brand Navigation: High-res TF Logo + TERRAFLUX | PLANETARY INTELLIGENCE
  - Top-Right Dark Pill Badge: (TF) TerraFlux
  - Primary Title & Subtitle with crisp vector calendar glyph
  - Inner Viewport Card: Rounded rectangle (#F0F7FF, #BFDBFE) enclosing plot/map
  - Provenance Footer: Vector Layers icon, Data Source, Vector Globe icon, Projection, Date, and standalone TF mark
"""

import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

# In-memory cache for cropped and transformed brand assets
_ASSET_CACHE: Dict[str, Any] = {}


def _resolve_asset_path() -> Optional[Path]:
    """Locate the updated TerraFlux logo file from known backend paths."""
    candidates = [
        # Subfolder if user placed it in an updated logo folder
        Path(__file__).resolve().parent.parent.parent / "assets" / "updated logo" / "logo updated.png",
        Path(__file__).resolve().parent.parent.parent / "assets" / "updated logo" / "logo.png",
        # Direct asset folder
        Path(__file__).resolve().parent.parent.parent / "assets" / "logo updated.png",
        Path(__file__).resolve().parent.parent.parent / "assets" / "logo.png",
        Path(__file__).resolve().parent.parent.parent / "assets" / "logo_rounded.png",
    ]
    for p in candidates:
        if p.is_file():
            return p
    # Search recursively in backend/assets
    assets_dir = Path(__file__).resolve().parent.parent.parent / "assets"
    if assets_dir.is_dir():
        for ext in [".png", ".PNG"]:
            found = list(assets_dir.rglob(f"*logo*{ext}"))
            if found:
                return found[0]
    return None


def load_brand_assets() -> Dict[str, Any]:
    """
    Loads, crops, and caches brand assets:
      - 'full_logo': Dark navy TF mark + TERRAFLUX wordmark
      - 'tf_mark': Dark navy standalone TF glyph
      - 'white_full': Inverted white version for dark theme
      - 'white_tf': Inverted white TF glyph for dark pill badge
    """
    global _ASSET_CACHE
    if "full_logo" in _ASSET_CACHE:
        return _ASSET_CACHE

    asset_path = _resolve_asset_path()
    if not asset_path or not asset_path.exists():
        return {}

    try:
        img = Image.open(asset_path).convert("RGBA")
        arr = np.array(img)
        alpha = arr[:, :, 3] > 40

        if not np.any(alpha):
            return {}

        ys, xs = np.where(alpha)
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        # Check if wide banner format (logo updated.png is ~2135 x 736)
        if img.width > img.height * 1.8:
            # Standalone TF mark is on the left before x ≈ 565
            tf_mask = alpha & (np.arange(arr.shape[1]) <= 565)
            if np.any(tf_mask):
                tys, txs = np.where(tf_mask)
                tf_crop = img.crop((max(0, txs.min() - 4), max(0, tys.min() - 4), min(img.width, txs.max() + 4), min(img.height, tys.max() + 4)))
            else:
                tf_crop = img.crop((x_min, y_min, x_min + int((x_max - x_min) * 0.25), y_max))

            full_crop = img.crop((max(0, x_min - 4), max(0, y_min - 4), min(img.width, x_max + 4), min(img.height, y_max + 4)))
        else:
            # Square asset (logo_rounded.png)
            tf_crop = img.crop((x_min, y_min, x_max, y_max))
            full_crop = tf_crop

        # Build white inverted versions
        tf_arr = np.array(tf_crop)
        white_tf_arr = tf_arr.copy()
        white_tf_arr[:, :, :3] = 255
        white_tf = Image.fromarray(white_tf_arr)

        full_arr = np.array(full_crop)
        white_full_arr = full_arr.copy()
        white_full_arr[:, :, :3] = 255
        white_full = Image.fromarray(white_full_arr)

        _ASSET_CACHE = {
            "full_logo": full_crop,
            "tf_mark": tf_crop,
            "white_full": white_full,
            "white_tf": white_tf,
        }
    except Exception as e:
        print(f"[frame] Warning: unable to process brand asset: {e}")
        _ASSET_CACHE = {}

    return _ASSET_CACHE


def draw_outer_canvas(fig: plt.Figure, theme: Dict[str, Any]):
    """Applies outer canvas background color."""
    theme = theme or {}
    fig.patch.set_facecolor(theme.get("bg_color", "#ffffff"))


def draw_inner_card(
    fig: plt.Figure,
    rect: Tuple[float, float, float, float] = (0.05, 0.080, 0.90, 0.725),
    theme: Optional[Dict[str, Any]] = None,
    rounding_size: float = 0.02,
):
    """
    Renders the rounded-corner card viewport container behind plot/map axes.
    rect format: (left, bottom, width, height) in figure coordinates.
    Uses a dedicated background axes with zorder=-100 so it never covers plot/map data.
    """
    theme = theme or {}
    card_fill = theme.get("card_fill", "#f0f7ff")
    card_border = theme.get("card_border", "#bfdbfe")

    ax_card = fig.add_axes(list(rect), zorder=-100)
    card = patches.FancyBboxPatch(
        (0, 0),
        1,
        1,
        boxstyle=f"round,pad=0.015,rounding_size={rounding_size}",
        transform=ax_card.transAxes,
        facecolor=card_fill,
        edgecolor=card_border,
        linewidth=1.2,
        zorder=-100,
    )
    ax_card.add_patch(card)
    ax_card.axis("off")
    return card


def draw_header_banner(
    fig: plt.Figure,
    title: str,
    subtitle: str = "",
    theme: Optional[Dict[str, Any]] = None,
    font_scale: float = 1.0,
    show_badge: bool = False,
):
    """
    Renders the top header section with equal vertical rhythm:
      - Top-Left: Logo asset + TERRAFLUX | PLANETARY INTELLIGENCE (y ≈ 0.958)
      - Primary Title: Bold large typography (y ≈ 0.906)
      - Subtitle Row: Vector calendar icon + date range (y ≈ 0.852)
      - Inner Card Top: (y ≈ 0.805)
    """
    theme = theme or {}
    is_dark = (theme.get("bg_color", "#ffffff") in ["#0b0f19", "#111827"])
    accent_blue = theme.get("accent_blue", "#2563eb" if not is_dark else "#38bdf8")
    text_color = theme.get("text_color", "#0f172a")
    sub_color = theme.get("subtitle_color", "#475569")
    assets = load_brand_assets()

    # 1. Top-Left Brand Identity (Center y ≈ 0.958)
    if "full_logo" in assets:
        logo_img = assets["white_full"] if is_dark else assets["full_logo"]
        ax_logo = fig.add_axes([0.05, 0.938, 0.15, 0.040])
        ax_logo.imshow(logo_img)
        ax_logo.axis("off")

        # Divider & Subtitle next to logo
        fig.text(0.208, 0.958, "|", fontsize=max(9, int(11 * font_scale)), color="#cbd5e1" if not is_dark else "#475569", va="center")
        fig.text(
            0.222, 0.958,
            "PLANETARY INTELLIGENCE",
            fontsize=max(7, int(8.5 * font_scale)),
            color=accent_blue,
            fontweight="bold",
            va="center",
        )
    else:
        # Fallback text logo if asset missing
        fig.text(
            0.05, 0.958,
            "TERRAFLUX",
            fontsize=max(9, int(11 * font_scale)),
            fontweight="bold",
            color=text_color,
            va="center",
        )
        fig.text(0.145, 0.958, "|", fontsize=max(9, int(11 * font_scale)), color="#cbd5e1", va="center")
        fig.text(
            0.158, 0.958,
            "PLANETARY INTELLIGENCE",
            fontsize=max(7, int(8.5 * font_scale)),
            color=accent_blue,
            fontweight="bold",
            va="center",
        )

    # Note: Top-right logo badge is removed per user specification.

    # 3. Main Figure Title (Layer Type - Region) centered at y = 0.906 (equal ~34px distance)
    fig.text(
        0.05, 0.906,
        title,
        fontsize=max(11, int(17.5 * font_scale)),
        fontweight="bold",
        color=text_color,
        va="center",
    )

    # 4. Subtitle Row with Vector Calendar Icon centered at y = 0.852 (equal ~34px distance)
    if subtitle:
        # Vector Calendar Icon
        ax_cal = fig.add_axes([0.05, 0.841, 0.015, 0.022])
        ax_cal.set_xlim(0, 1)
        ax_cal.set_ylim(0, 1)
        cal_rect = patches.FancyBboxPatch(
            (0.1, 0.1), 0.8, 0.75,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor="#ffffff" if not is_dark else "#1e293b",
            edgecolor=accent_blue,
            linewidth=1.0,
        )
        ax_cal.add_patch(cal_rect)
        ax_cal.fill_between([0.1, 0.9], 0.65, 0.85, color=accent_blue)
        ax_cal.plot([0.3, 0.3], [0.8, 0.95], color=accent_blue, linewidth=1.2)
        ax_cal.plot([0.7, 0.7], [0.8, 0.95], color=accent_blue, linewidth=1.2)
        ax_cal.axis("off")

        # Clean arrow if contains ->
        clean_sub = subtitle.replace("->", " → ")
        fig.text(
            0.068, 0.852,
            clean_sub,
            fontsize=max(7.5, int(9.5 * font_scale)),
            color=sub_color,
            va="center",
        )


def draw_footer_banner(
    fig: plt.Figure,
    data_source: str = "ERA5 Reanalysis",
    projection: str = "WGS84 (EPSG:4326)",
    theme: Optional[Dict[str, Any]] = None,
    font_scale: float = 1.0,
    show_projection: bool = True,
    temporal_meta: Optional[str] = None,
):
    """
    Renders the metadata footer row matching the reference design:
      - Left: Vector layers icon + Data Source
      - Center: Vector globe icon + Projection / Temporal resolution + Date
      - Right: Standalone TF mark
    """
    today_str = datetime.now().strftime("%Y-%m-%d")
    theme = theme or {}
    is_dark = (theme.get("bg_color", "#ffffff") in ["#0b0f19", "#111827"])
    accent_blue = theme.get("accent_blue", "#2563eb" if not is_dark else "#38bdf8")
    dim_color = theme.get("dim_color", "#64748b")
    assets = load_brand_assets()

    # 1. Bottom-Left Vector Layers Icon + Provenance
    ax_layers = fig.add_axes([0.05, 0.030, 0.020, 0.030])
    circ = patches.Circle(
        (0.5, 0.5), 0.45,
        facecolor="#dbeafe" if not is_dark else "#1e293b",
        edgecolor="#bfdbfe" if not is_dark else "#334155",
        linewidth=0.7,
    )
    ax_layers.add_patch(circ)
    for offset, alpha in [(-0.15, 0.6), (0.0, 0.8), (0.15, 1.0)]:
        diamond = patches.Polygon(
            [
                (0.5, 0.5 + offset + 0.10),
                (0.72, 0.5 + offset),
                (0.5, 0.5 + offset - 0.10),
                (0.28, 0.5 + offset),
            ],
            closed=True,
            facecolor=accent_blue,
            edgecolor=accent_blue,
            linewidth=0.6,
            alpha=alpha,
        )
        ax_layers.add_patch(diamond)
    ax_layers.set_xlim(0, 1)
    ax_layers.set_ylim(0, 1)
    ax_layers.axis("off")

    left_text = f"Data Source: {data_source}  ·  High Precision Gridded Sampling"
    fig.text(
        0.075, 0.045,
        left_text,
        fontsize=max(6.5, int(8.5 * font_scale)),
        color=dim_color,
        va="center",
    )

    # 2. Bottom-Center Vector Globe Icon & Metadata
    ax_globe = fig.add_axes([0.45, 0.032, 0.018, 0.026])
    ax_globe.set_xlim(0, 1)
    ax_globe.set_ylim(0, 1)
    globe_circ = patches.Circle((0.5, 0.5), 0.45, facecolor="none", edgecolor=dim_color, linewidth=0.9)
    ax_globe.add_patch(globe_circ)
    ax_globe.plot([0.05, 0.95], [0.5, 0.5], color=dim_color, linewidth=0.7)
    ax_globe.add_patch(patches.Ellipse((0.5, 0.5), 0.5, 0.9, facecolor="none", edgecolor=dim_color, linewidth=0.7))
    ax_globe.axis("off")

    if show_projection:
        center_text = f"Projection: {projection}   |   Generated by TerraFlux ({today_str})"
    else:
        meta_label = temporal_meta or "Temporal: Daily Gridded Reanalysis"
        center_text = f"{meta_label}   |   Generated by TerraFlux ({today_str})"

    fig.text(
        0.472, 0.045,
        center_text,
        fontsize=max(6.5, int(8.5 * font_scale)),
        color=dim_color,
        va="center",
    )

    # 3. Bottom-Right Standalone TF Mark
    if "tf_mark" in assets:
        tf_img = assets["white_tf"] if is_dark else assets["tf_mark"]
        ax_tf = fig.add_axes([0.925, 0.028, 0.025, 0.035])
        ax_tf.imshow(tf_img)
        ax_tf.axis("off")
