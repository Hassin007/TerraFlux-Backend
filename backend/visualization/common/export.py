"""
Export engine for rendering Matplotlib figures into PNG, SVG, or PDF buffers.
"""

import io
import base64
import threading
import matplotlib.pyplot as plt
from typing import Tuple

# Global re-entrant lock to protect concurrent Matplotlib rendering and buffer exports
MATPLOTLIB_RENDER_LOCK = threading.RLock()


def export_figure_to_buffer(
    fig: plt.Figure,
    format_type: str = "png",
    dpi: int = 300,
    transparent: bool = False,
) -> io.BytesIO:
    """
    Renders a Matplotlib Figure into an in-memory BytesIO stream with high fidelity.
    
    Supported formats:
      - 'png': High-DPI raster
      - 'svg': Vector graphics
      - 'pdf': Publication-grade vector PDF
    """
    buf = io.BytesIO()
    fmt = format_type.lower().strip()
    if fmt not in ["png", "svg", "pdf"]:
        fmt = "png"

    # Save with tight bounding box to preserve metadata headers and footers
    fig.savefig(
        buf,
        format=fmt,
        dpi=dpi,
        transparent=transparent,
        facecolor=fig.get_facecolor(),
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.25,
    )
    buf.seek(0)
    return buf


def export_figure_to_base64(
    fig: plt.Figure,
    format_type: str = "png",
    dpi: int = 150,
) -> str:
    """
    Renders a figure to a base64 encoded data URI for instant web preview.
    """
    buf = export_figure_to_buffer(fig, format_type=format_type, dpi=dpi)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if format_type == "png" else f"image/{format_type}+xml"
    return f"data:{mime};base64,{encoded}"
