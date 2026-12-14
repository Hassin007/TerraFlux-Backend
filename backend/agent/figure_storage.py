"""
Figure storage and lazy TTL cleanup for generated agent figures (FR-6, FR-8).
Manages storage of figures in data/agent_generated/ with collision-resistant
and unguessable filenames, and provides a lazy sweep mechanism on write.
"""

import asyncio
import logging
import re
import secrets
import shutil
import time
import unicodedata
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Optional, Union

from gridfs import AsyncGridFSBucket
from gridfs.errors import NoFile
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from backend.config import settings

logger = logging.getLogger("agent.figure_storage")

AGENT_FIGURE_TTL_HOURS = getattr(settings, "AGENT_FIGURE_TTL_HOURS", 12)
AGENT_GENERATED_DIR: Path = getattr(settings, "AGENT_GENERATED_DIR", settings.BASE_DIR / "data" / "agent_generated")
_sweep_lock = Lock()


class SharedFigureStorage:
    """Keep generated figures in the same MongoDB database as their conversations."""

    def __init__(self, database: AsyncDatabase):
        self.bucket = AsyncGridFSBucket(database, bucket_name="chat_figures")
        self.expirations = database.chat_figure_expirations

    async def ensure_indexes(self) -> None:
        await self.expirations.create_index("expires_at")

    async def save(self, source_path: str, region: str, variable: str, figure_type: str) -> str:
        source = Path(source_path)
        filename = generate_secure_filename(region, variable, figure_type, source.suffix)
        expires_at = datetime.now(timezone.utc) + timedelta(hours=AGENT_FIGURE_TTL_HOURS)
        file_input = await asyncio.to_thread(source.open, "rb")
        try:
            # Register expiry before writing chunks so an interrupted upload can expire too.
            await self.expirations.insert_one({"_id": filename, "expires_at": expires_at})
            async with self.bucket.open_upload_stream_with_id(
                filename, filename, metadata={"expires_at": expires_at},
            ) as upload:
                while chunk := await asyncio.to_thread(file_input.read, upload.chunk_size):
                    await upload.write(chunk)
        finally:
            await asyncio.to_thread(file_input.close)
            try:
                await asyncio.to_thread(source.unlink, missing_ok=True)
            except OSError:
                logger.warning("Could not remove the staged chat figure")
        return filename

    async def open(self, filename: str):
        try:
            return await self.bucket.open_download_stream(filename)
        except NoFile:
            return None

    async def purge_expired(self) -> None:
        expired = self.expirations.find({"expires_at": {"$lte": datetime.now(timezone.utc)}}, {"_id": 1})
        async for entry in expired:
            filename = entry["_id"]
            # GridFS removes remaining chunks even if the upload never created a file document.
            with suppress(NoFile):
                await self.bucket.delete(filename)
            await self.expirations.delete_one({"_id": filename})

    async def maintain_expiry(self) -> None:
        while True:
            try:
                await self.purge_expired()
            except PyMongoError:
                logger.warning("Could not purge expired chat figures")
            await asyncio.sleep(15 * 60)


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
    Removes expired files and stores the newly rendered file under a
    collision-resistant name. Concurrent saves share the sweep already in progress.

    Returns the filename only (e.g. 'sindh_precipitation_trend_20260821_143022_a1b2c3d4.png').
    """
    dest_dir = Path(target_dir or AGENT_GENERATED_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sweep expired figures first
    if _sweep_lock.acquire(blocking=False):
        try:
            sweep_expired_figures(target_dir=dest_dir, ttl_hours=ttl_hours)
        finally:
            _sweep_lock.release()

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
    if not src.is_file():
        raise FileNotFoundError(src)
    try:
        shutil.move(str(src), str(dest_path))
    except OSError as e:
        logger.warning(f"Could not move figure, copying instead: {e}")
        try:
            shutil.copy2(str(src), str(dest_path))
        except OSError:
            dest_path.unlink(missing_ok=True)
            raise

    logger.info(f"Saved generated figure to {dest_path}")
    return filename
