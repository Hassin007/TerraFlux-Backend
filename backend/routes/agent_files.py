"""
Agent generated files endpoint (Feature 6: FR-7, NFR-4).
Serves generated figures from data/agent_generated/ with strict path-traversal
guards, regex pattern validation, and TTL enforcement.
"""

import logging
import re
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse, StreamingResponse

from backend.config import settings
from backend.agent.history import ChatHistory, require_history
from backend.auth import SignedInAccount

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
async def get_generated_file(filename: str, account: SignedInAccount, history: ChatHistory = Depends(require_history)):
    """Serve private figures from shared storage or the legacy local directory."""
    clean_filename = urllib.parse.unquote(filename or "").strip()

    # 1. Reject path traversal or malformed filename pattern before filesystem access
    if not clean_filename or not FILENAME_REGEX.match(clean_filename) or ".." in clean_filename or "/" in clean_filename or "\\" in clean_filename:
        logger.warning(f"Security/Validation: Blocked invalid file access attempt for '{filename}'")
        raise HTTPException(status_code=404, detail="File not found")

    if not await history.owns_figure(account.uid, clean_filename):
        raise HTTPException(status_code=404, detail="File not found")

    media_type = MEDIA_TYPES[Path(clean_filename).suffix.lower()]
    headers = {"Content-Disposition": f'inline; filename="{clean_filename}"', "Cache-Control": "no-store"}
    shared_file = await history.figures.open(clean_filename)
    if shared_file is not None:
        if shared_file.metadata["expires_at"] <= datetime.now(timezone.utc):
            await shared_file.close()
            raise HTTPException(status_code=404, detail="File not found")

        async def contents():
            async with shared_file:
                while chunk := await shared_file.readchunk():
                    yield chunk

        return StreamingResponse(
            contents(), media_type=media_type,
            headers={**headers, "Content-Length": str(shared_file.length)},
        )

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

    return FileResponse(path=str(file_path), media_type=media_type, headers=headers)
