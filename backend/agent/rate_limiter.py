"""
Rate limiter for LLM calls (FR-1, NFR-1).
Implements a token-bucket rate limiter to enforce Gemini free-tier RPM limits
without dropping or reordering requests.
"""

import logging
import threading
import time
from backend.agent.guardrails import LLM_RPM_LIMIT
from backend.agent.tool_logging import usage_tracker

logger = logging.getLogger("agent.rate_limiter")


class RateLimiter:
    """
    Thread-safe token-bucket rate limiter.
    Ensures that calls do not exceed rpm_limit per minute.
    Requests block and wait if tokens are currently depleted.
    """

    def __init__(self, rpm_limit: int = LLM_RPM_LIMIT):
        self.rpm_limit = rpm_limit
        self.capacity = float(rpm_limit)
        self.tokens = float(rpm_limit)
        self.fill_rate = float(rpm_limit) / 60.0  # tokens added per second
        self.last_update = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """
        Blocks until a token is available, then consumes one token
        and records a Gemini LLM call in the daily usage counter.
        """
        with self._lock:
            while True:
                now = time.monotonic()
                elapsed = now - self.last_update
                self.last_update = now

                # Replenish tokens based on elapsed time
                self.tokens = min(self.capacity, self.tokens + elapsed * self.fill_rate)

                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    break

                # Not enough tokens; calculate required sleep time
                needed = 1.0 - self.tokens
                sleep_time = needed / self.fill_rate
                logger.debug(f"Rate limit reached ({self.rpm_limit} RPM). Sleeping for {sleep_time:.2f}s...")
                time.sleep(sleep_time)

        # Record LLM call in usage tracker
        usage_tracker.record_gemini_call()


# ⚠️ SINGLE-PROCESS CONSTRAINT (TF-SDD-F06 Section 8, NFR-1):
# This singleton instance is process-wide and shared across all concurrent HTTP requests
# (/api/agent/analyze and /api/agent/chat). This design explicitly assumes the server runs
# as a single process. If multiple worker processes are spawned (e.g. uvicorn --workers 4),
# each worker process will maintain its own isolated RateLimiter instance and real aggregate
# request throughput across all workers could quietly exceed the 15 RPM Gemini free-tier ceiling.
gemini_rate_limiter = RateLimiter(rpm_limit=LLM_RPM_LIMIT)
