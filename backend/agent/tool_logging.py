import json
import logging
from logging.handlers import RotatingFileHandler
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from backend.config import settings
from backend.agent.guardrails import (
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    LLM_RPD_LIMIT,
    LLM_RPD_WARNING_THRESHOLD,
)
from backend.models.agent import (
    DailyUsageCounters,
    ToolCallLogEntry,
    ToolTimeoutError,
    TooManyChildRegionsError,
)

logger = logging.getLogger("agent.guardrails")

# Ensure artifacts/logs directory exists
BASE_DIR = Path(__file__).resolve().parent.parent.parent
LOG_DIR = BASE_DIR / "artifacts" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
GUARDRAILS_LOG_FILE = LOG_DIR / "guardrails.log"

# Dedicated audit logger with RotatingFileHandler (10MB max, 5 backups)
audit_logger = logging.getLogger("guardrails.audit")
audit_logger.setLevel(logging.INFO)
if not audit_logger.handlers:
    _handler = RotatingFileHandler(
        str(GUARDRAILS_LOG_FILE),
        maxBytes=getattr(settings, "LOG_ROTATION_MAX_BYTES", 10 * 1024 * 1024),
        backupCount=getattr(settings, "LOG_ROTATION_BACKUP_COUNT", 5),
        encoding="utf-8",
    )
    _handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(_handler)


def _sanitize_value(val: Any) -> Any:
    """Sanitizes argument values to avoid logging full GeoJSON, large lists, or sensitive payloads (NFR-2)."""
    if isinstance(val, dict):
        if "type" in val and ("features" in val or "coordinates" in val):
            return {
                "type": val.get("type"),
                "features_count": len(val.get("features", [])) if "features" in val else None,
            }
        return {k: _sanitize_value(v) for k, v in list(val.items())[:10]}
    elif isinstance(val, list):
        if len(val) > 10:
            return f"[List of {len(val)} items: {_sanitize_value(val[:3])}...]"
        return [_sanitize_value(item) for item in val]
    elif isinstance(val, str):
        if len(val) > 200:
            return val[:200] + f"... (truncated, total length {len(val)})"
        return val
    return val


def _sanitize_args(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitizes tool arguments dictionary."""
    return {k: _sanitize_value(v) for k, v in kwargs.items()}


class DailyUsageTracker:
    """
    In-memory daily usage tracking for Gemini and NVIDIA NIM calls.
    Thread-safe and resets on date change or restart.
    """

    def __init__(self, gemini_limit: int = LLM_RPD_LIMIT, warning_threshold: int = LLM_RPD_WARNING_THRESHOLD):
        self._lock = threading.Lock()
        self.gemini_limit = gemini_limit
        self.warning_threshold = warning_threshold
        self._current_date = self._get_today_str()
        self.gemini_llm_calls = 0
        self.nim_topic_calls = 0
        self.warning_triggered = False

    def _get_today_str(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _check_date_rollover(self):
        today = self._get_today_str()
        if today != self._current_date:
            self._current_date = today
            self.gemini_llm_calls = 0
            self.nim_topic_calls = 0
            self.warning_triggered = False

    def record_gemini_call(self) -> DailyUsageCounters:
        with self._lock:
            self._check_date_rollover()
            self.gemini_llm_calls += 1
            if self.gemini_llm_calls >= self.warning_threshold and not self.warning_triggered:
                self.warning_triggered = True
                logger.warning(
                    f"⚠️ DAILY USAGE WARNING: Gemini LLM call count reached {self.gemini_llm_calls} "
                    f"(>= {self.warning_threshold} threshold of {self.gemini_limit} RPD ceiling)."
                )
            return self.get_counters_locked()

    def record_nim_call(self) -> DailyUsageCounters:
        with self._lock:
            self._check_date_rollover()
            self.nim_topic_calls += 1
            return self.get_counters_locked()

    def get_counters(self) -> DailyUsageCounters:
        with self._lock:
            self._check_date_rollover()
            return self.get_counters_locked()

    def get_counters_locked(self) -> DailyUsageCounters:
        return DailyUsageCounters(
            date=self._current_date,
            gemini_llm_calls=self.gemini_llm_calls,
            gemini_llm_call_limit=self.gemini_limit,
            warning_triggered=self.warning_triggered,
            nim_topic_calls=self.nim_topic_calls,
        )

    def reset(self):
        with self._lock:
            self._current_date = self._get_today_str()
            self.gemini_llm_calls = 0
            self.nim_topic_calls = 0
            self.warning_triggered = False


usage_tracker = DailyUsageTracker()


class ToolCallGuard:
    """
    Wraps tool executions (domain tools and topic guard) with timeout enforcement
    and writes exactly one structured log entry per execution (FR-4, FR-8).
    """

    def __init__(self, log_file: Optional[Path] = GUARDRAILS_LOG_FILE):
        self.log_file = log_file

    def _write_log(self, entry: ToolCallLogEntry):
        entry_json = entry.model_dump_json()
        logger.info(f"[TOOL_LOG] {entry_json}")
        audit_logger.info(entry_json)

    def run(
        self,
        fn: Callable,
        tool_name: str,
        timeout_seconds: int = DEFAULT_TOOL_TIMEOUT_SECONDS,
        args_summary: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        """
        Executes fn(**kwargs) with a hard timeout.
        Logs a ToolCallLogEntry with outcome in ['success', 'error', 'timeout', 'capped', 'blocked'].
        """
        start_time = time.time()
        timestamp = datetime.now(timezone.utc).isoformat()
        sanitized_args = args_summary if args_summary is not None else _sanitize_args(kwargs)

        outcome = "success"
        error_message: Optional[str] = None
        result = None

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fn, **kwargs)

        try:
            result = future.result(timeout=timeout_seconds)
            return result
        except FuturesTimeoutError:
            outcome = "timeout"
            error_message = f"Tool '{tool_name}' timed out after {timeout_seconds} seconds"
            raise ToolTimeoutError(error_message)
        except TooManyChildRegionsError as e:
            outcome = "capped"
            error_message = str(e)
            raise
        except Exception as e:
            outcome = "error"
            error_message = f"{type(e).__name__}: {str(e)}"
            raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            duration_ms = int((time.time() - start_time) * 1000)
            entry = ToolCallLogEntry(
                timestamp=timestamp,
                tool_name=tool_name,
                arguments_summary=sanitized_args,
                duration_ms=duration_ms,
                outcome=outcome,
                error_message=error_message,
            )
            self._write_log(entry)

    def log_direct(
        self,
        tool_name: str,
        outcome: str,
        duration_ms: int,
        args_summary: Dict[str, Any],
        error_message: Optional[str] = None,
    ):
        """Allows direct logging of pre-computed operations (e.g. topic guard result)."""
        timestamp = datetime.now(timezone.utc).isoformat()
        entry = ToolCallLogEntry(
            timestamp=timestamp,
            tool_name=tool_name,
            arguments_summary=_sanitize_args(args_summary),
            duration_ms=duration_ms,
            outcome=outcome,
            error_message=error_message,
        )
        self._write_log(entry)


tool_call_guard = ToolCallGuard()
