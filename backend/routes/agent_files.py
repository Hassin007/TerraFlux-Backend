"""
Agent generated files endpoint (Feature 6: FR-7, NFR-4).
Serves generated figures from data/agent_generated/ with strict path-traversal
guards, regex pattern validation, and TTL enforcement.
"""

import logging
import os
import re
import time
import urllib.parse
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.config import settings

logger = logging.getLogger("routes.agent_files")

router = APIRouter(prefix="/api/agent/files", tags=["Agent Files"])

# Strict filename pattern validation (NFR-4)
FILENAME_REGEX = re.compile(r"^[a-zA-Z0-9_\-]+\.(png|svg|pdf)$", re.IGNORECASE)

MEDIA_TYPES = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
}

AGENT_GENERATED_DIR: Path = getattr(
    settings, "AGENT_GENERATED_DIR", settings.BASE_DIR / "data" / "agent_generated"
)
AGENT_FIGURE_TTL_HOURS = getattr(settings, "AGENT_FIGURE_TTL_HOURS", 12)


@router.get("/{filename}")
async def get_generated_file(filename: str):
    """
    Serves a generated figure from data/agent_generated/ (FR-7, NFR-4).
    Validates filename against expected pattern before touching the filesystem.
    Returns 404 for missing, expired, or malformed filenames without directory listings.
    """
    clean_filename = urllib.parse.unquote(filename or "").strip()

    # 1. Reject path traversal or malformed filename pattern before filesystem access
    if not clean_filename or not FILENAME_REGEX.match(clean_filename) or ".." in clean_filename or "/" in clean_filename or "\\" in clean_filename:
        logger.warning(f"Security/Validation: Blocked invalid file access attempt for '{filename}'")
        raise HTTPException(status_code=404, detail="File not found")

    target_dir = AGENT_GENERATED_DIR.resolve()
    file_path = (AGENT_GENERATED_DIR / clean_filename).resolve()

    # 2. Strict directory boundary check
    if file_path.parent != target_dir:
        logger.warning(f"Security: Blocked path-traversal breakout attempt: '{filename}'")
        raise HTTPException(status_code=404, detail="File not found")

    # 3. Check existence
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    # 4. Check TTL expiration
    cutoff_seconds = AGENT_FIGURE_TTL_HOURS * 3600.0
    try:
        mtime = file_path.stat().st_mtime
        if (time.time() - mtime) > cutoff_seconds:
            # File expired: clean it up lazily and return 404
            file_path.unlink(missing_ok=True)
            logger.info(f"File '{filename}' expired past TTL ({AGENT_FIGURE_TTL_HOURS}h), returning 404.")
            raise HTTPException(status_code=404, detail="File not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"Could not verify file mtime for {filename}: {e}")

    # 5. Serve the file
    ext = file_path.suffix.lower()
    media_type = MEDIA_TYPES.get(ext, "application/octet-stream")
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{clean_filename}"'}
    )
