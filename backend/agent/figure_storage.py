"""
Figure storage and lazy TTL cleanup for generated agent figures (FR-6, FR-8).
Manages storage of figures in data/agent_generated/ with collision-resistant
and unguessable filenames, and provides a lazy sweep mechanism on write.
"""

import logging
import os
import re
import secrets
import shutil
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from backend.config import settings

logger = logging.getLogger("agent.figure_storage")

AGENT_FIGURE_TTL_HOURS = getattr(settings, "AGENT_FIGURE_TTL_HOURS", 12)
AGENT_GENERATED_DIR: Path = getattr(settings, "AGENT_GENERATED_DIR", settings.BASE_DIR / "data" / "agent_generated")


def _slugify_ascii(text: str, fallback: str = "item") -> str:
    """Converts unicode characters to closest ASCII equivalent and replaces non-alphanumerics."""
    if not text:
        return fallback
    normalized = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "_", normalized.lower()).strip("_")
    return cleaned or fallback


def sweep_expired_figures(
    target_dir: Optional[Path] = None,
    ttl_hours: Optional[float] = None,
) -> int:
    """
    Sweeps target_dir for any files older than ttl_hours and deletes them (FR-8).
    Runs lazily upon figure generation.

    Returns the number of deleted expired files.
    """
    directory = Path(target_dir or AGENT_GENERATED_DIR)
    ttl = float(ttl_hours if ttl_hours is not None else AGENT_FIGURE_TTL_HOURS)

    if not directory.exists() or not directory.is_dir():
        return 0

    cutoff_seconds = ttl * 3600.0
    now = time.time()
    deleted_count = 0

    try:
        for entry in directory.iterdir():
            if entry.is_file():
                try:
                    mtime = entry.stat().st_mtime
                    age_seconds = now - mtime
                    if age_seconds > cutoff_seconds:
                        entry.unlink()
                        deleted_count += 1
                        logger.info(
                            f"Deleted expired figure: {entry.name} "
                            f"(age: {age_seconds / 3600.0:.2f}h > TTL: {ttl:.2f}h)"
                        )
                except Exception as e:
                    logger.warning(f"Failed to check/delete figure {entry.name}: {e}")
    except Exception as e:
        logger.error(f"Error sweeping figure directory {directory}: {e}")

    return deleted_count


def generate_secure_filename(
    region_name: str,
    variable: str,
    figure_type: str,
    extension: str = "png",
) -> str:
    """
    Generates a collision-resistant, unguessable filename following:
    {region}_{variable}_{figuretype}_{timestamp}_{random_token}.{ext} (FR-6).
    Ensures safe ASCII slugification for unicode regions.
    """
    safe_region = _slugify_ascii(region_name, fallback="region")
    safe_var = _slugify_ascii(variable, fallback="variable")
    safe_fig = _slugify_ascii(figure_type, fallback="figure")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    random_token = secrets.token_hex(4)  # 8 hex characters, unguessable
    ext = extension.lstrip(".").lower() or "png"

    return f"{safe_region}_{safe_var}_{safe_fig}_{timestamp}_{random_token}.{ext}"


def save_generated_figure(
    source_path: Union[str, Path],
    region_name: str,
    variable: str,
    figure_type: str,
    ttl_hours: Optional[float] = None,
    target_dir: Optional[Path] = None,
) -> str:
    """
    Sweeps target_dir for anything older than AGENT_FIGURE_TTL_HOURS and deletes it,
    then moves or copies the newly rendered file into data/agent_generated/ with a
    collision-resistant, hard-to-guess filename (FR-6, FR-8).

    Returns the filename only (e.g. 'sindh_precipitation_trend_20260821_143022_a1b2c3d4.png').
    """
    dest_dir = Path(target_dir or AGENT_GENERATED_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sweep expired figures first
    sweep_expired_figures(target_dir=dest_dir, ttl_hours=ttl_hours)

    # 2. Generate secure destination filename
    src = Path(source_path)
    ext = src.suffix.lstrip(".") if src.suffix else "png"
    filename = generate_secure_filename(
        region_name=region_name,
        variable=variable,
        figure_type=figure_type,
        extension=ext,
    )
    dest_path = dest_dir / filename

    # 3. Save into destination directory
    if src.exists():
        try:
            # Move source file to destination to avoid duplicate storage
            shutil.move(str(src), str(dest_path))
        except Exception as e:
            logger.warning(f"Could not move figure, copying instead: {e}")
            shutil.copy2(str(src), str(dest_path))
    else:
        logger.warning(f"Source figure path {src} does not exist when saving to agent_generated")

    logger.info(f"Saved generated figure to {dest_path}")
    return filename
