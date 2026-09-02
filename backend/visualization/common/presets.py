"""
Preset dimensions, aspect ratios, and DPI configurations for presentations, reports, and publications.
"""

from typing import Dict, Any, Tuple

PRESETS: Dict[str, Dict[str, Any]] = {
    "presentation_16_9": {
        "name": "Presentation (16:9)",
        "figsize": (13.33, 7.50),       # 1920 x 1080 at 144-150 dpi
        "dpi": 150,
        "aspect_ratio": "16:9",
        "description": "Optimized for widescreen slides (PowerPoint, Keynote, Google Slides)",
        "font_scale": 1.15,
    },
    "presentation_4_3": {
        "name": "Presentation (4:3)",
        "figsize": (10.0, 7.50),        # 4:3 standard slides
        "dpi": 150,
        "aspect_ratio": "4:3",
        "description": "Standard 4:3 presentation slides",
        "font_scale": 1.05,
    },
    "report_a4_landscape": {
        "name": "Report (A4 Landscape)",
        "figsize": (11.69, 8.27),       # A4 landscape (297 x 210 mm)
        "dpi": 300,
        "aspect_ratio": "1.414:1",
        "description": "Full-page horizontal layout for PDF briefings and technical reports",
        "font_scale": 1.0,
    },
    "report_a4_portrait": {
        "name": "Report (A4 Portrait)",
        "figsize": (8.27, 11.69),       # A4 portrait (210 x 297 mm)
        "dpi": 300,
        "aspect_ratio": "1:1.414",
        "description": "Vertical document layout for thesis and report pages",
        "font_scale": 0.95,
    },
    "publication_single_col": {
        "name": "Journal (Single Column)",
        "figsize": (3.50, 2.80),        # Standard 89mm width for Nature/Science/Elsevier
        "dpi": 300,
        "aspect_ratio": "5:4",
        "description": "Single-column format for academic papers and peer-reviewed journals",
        "font_scale": 0.85,
    },
    "publication_double_col": {
        "name": "Journal (Double Column)",
        "figsize": (7.00, 4.20),        # Standard 178mm width
        "dpi": 300,
        "aspect_ratio": "16:10",
        "description": "Full page-width 2-column figure for peer-reviewed papers",
        "font_scale": 0.95,
    },
    "square_1_1": {
        "name": "Square (1:1)",
        "figsize": (8.00, 8.00),        # 1:1 square
        "dpi": 200,
        "aspect_ratio": "1:1",
        "description": "Square format for social media, briefings, and dashboard cards",
        "font_scale": 1.0,
    },
}


def get_preset_figsize(preset_key: str = "presentation_16_9", default_dpi: int = 150) -> Tuple[Tuple[float, float], int, float]:
    """
    Returns (figsize, dpi, font_scale) for the requested preset.
    """
    preset = PRESETS.get(preset_key, PRESETS["presentation_16_9"])
    figsize = preset["figsize"]
    dpi = preset.get("dpi", default_dpi)
    font_scale = preset.get("font_scale", 1.0)
    return figsize, dpi, font_scale
