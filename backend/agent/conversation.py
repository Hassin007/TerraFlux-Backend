"""
Server-side conversational memory, user fingerprint quotas, and 1-hour session / 2-hour cooldown management (Feature 7: TF-SDD-F07 v4).
Owns server-side ConversationState, composite user daily token quotas, user cooldown tracking, and 1-hour session duration enforcement.
"""

from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any
import uuid
import threading
import logging
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from backend.agent.guardrails import (
    CONVERSATION_SESSION_DURATION_HOURS,
    USER_COOLDOWN_HOURS,
    DAILY_USER_TOKEN_LIMIT,
    IP_CONVERSATION_COOLDOWN_HOURS,
    CONVERSATION_INACTIVITY_TIMEOUT_MINUTES,
)

logger = logging.getLogger("agent.conversation")

# Thread lock for in-memory stores
_STATE_LOCK = threading.Lock()


def _utcnow() -> datetime:
    """Returns current UTC datetime with tzinfo=timezone.utc."""
    return datetime.now(timezone.utc)


def _get_today_utc_str() -> str:
    """Returns current UTC date in YYYY-MM-DD format."""
    return _utcnow().strftime("%Y-%m-%d")


def get_next_utc_midnight() -> datetime:
    """Computes the exact datetime of the next UTC midnight rollover."""
    now = _utcnow()
    tomorrow = (now + timedelta(days=1)).date()
    return datetime(tomorrow.year, tomorrow.month, tomorrow.day, 0, 0, 0, tzinfo=timezone.utc)


class ConversationState(BaseModel):
    """Server-side state for an active conversation (FR-5, FR-6, SDD Section 5.3)."""
    conversation_id: str
    client_ip: str
    user_key: str = ""  # Composite unique identifier: f"{client_ip}:{anonymous_id}"
    messages: List[Dict[str, str]] = Field(default_factory=list)  # [{"role": "user"|"assistant", "content": str}, ...]
    tokens_used: int = 0
    created_at: datetime = Field(default_factory=_utcnow)  # Session start timestamp (1-hour window anchor)
    last_activity: datetime = Field(default_factory=_utcnow)
    ended: bool = False
    ended_reason: Optional[str] = None  # "token_limit" | "session_timeout" | "inactivity"


# In-memory storage structures
CONVERSATIONS: Dict[str, ConversationState] = {}
USER_COOLDOWNS: Dict[str, datetime] = {}  # user_key -> datetime when its cooldown clock was anchored
IP_COOLDOWNS = USER_COOLDOWNS  # Backward-compatible alias for test suites referencing IP_COOLDOWNS
USER_DAILY_TOKENS: Dict[str, Dict[str, Any]] = {}  # user_key -> {"date": "YYYY-MM-DD", "tokens_used": int}


def build_seed_messages(stored_messages: List[Dict[str, str]], new_query: str) -> List[BaseMessage]:
    """
    Converts server-stored narrative history turns into alternating
    HumanMessage/AIMessage objects and appends the new query at the end (Section 5.2).
    """
    messages: List[BaseMessage] = []
    for turn in stored_messages:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=new_query))
    return messages


def is_session_expired(state: ConversationState) -> bool:
    """
    Checks if the 1-hour session duration window from created_at has elapsed.
    """
    if not state or state.ended:
        return True
    now = _utcnow()
    created_time = state.created_at
    if created_time.tzinfo is None:
        created_time = created_time.replace(tzinfo=timezone.utc)
    session_end = created_time + timedelta(hours=CONVERSATION_SESSION_DURATION_HOURS)
    return now >= session_end


def check_user_daily_token_quota(user_key: str) -> Tuple[bool, int, datetime]:
    """
    Checks if a user (composite client_ip:anonymous_id) is within their daily 200,000 token limit.
    Returns:
        (allowed: bool, tokens_used: int, reset_at: datetime)
    """
    with _STATE_LOCK:
        today_str = _get_today_utc_str()
        reset_at = get_next_utc_midnight()

        user_record = USER_DAILY_TOKENS.get(user_key)
        if not user_record or user_record.get("date") != today_str:
            # New day or new user -> reset entry
            USER_DAILY_TOKENS[user_key] = {"date": today_str, "tokens_used": 0}
            return True, 0, reset_at

        tokens_used = user_record.get("tokens_used", 0)
        allowed = tokens_used < DAILY_USER_TOKEN_LIMIT
        return allowed, tokens_used, reset_at


def record_user_tokens(user_key: str, tokens: int) -> int:
    """
    Increments the daily token usage for a user and returns updated total tokens used.
    """
    if tokens <= 0 or not user_key:
        return 0

    with _STATE_LOCK:
        today_str = _get_today_utc_str()
        user_record = USER_DAILY_TOKENS.get(user_key)
        if not user_record or user_record.get("date") != today_str:
            user_record = {"date": today_str, "tokens_used": 0}
            USER_DAILY_TOKENS[user_key] = user_record

        user_record["tokens_used"] += tokens
        return user_record["tokens_used"]


def check_user_cooldown(user_key: str) -> Optional[datetime]:
    """
    Checks if a user_key is within the 2-hour cooldown window (USER_COOLDOWN_HOURS).
    Returns None if the user is allowed to start/continue a session.
    Returns the datetime when cooldown expires if currently rate-limited.
    """
    if USER_COOLDOWN_HOURS <= 0 or not user_key:
        return None

    with _STATE_LOCK:
        last_ended = USER_COOLDOWNS.get(user_key)
        if last_ended is None:
            return None

        if last_ended.tzinfo is None:
            last_ended = last_ended.replace(tzinfo=timezone.utc)

        cooldown_ends = last_ended + timedelta(hours=USER_COOLDOWN_HOURS)
        now = _utcnow()
        if now < cooldown_ends:
            return cooldown_ends
        return None


def check_ip_cooldown(client_ip: str) -> Optional[datetime]:
    """
    Backward-compatible wrapper for checking cooldown by client IP or composite key.
    """
    return check_user_cooldown(client_ip)


def sweep_inactive_conversations() -> int:
    """
    Opportunistically evicts conversations past their 1-hour session duration limit.
    Sets USER_COOLDOWNS anchored at created_at + 1 hour.
    Cleans up server memory and prunes expired cooldown records.
    Returns the count of evicted conversations.
    """
    now = _utcnow()
    evicted_count = 0

    with _STATE_LOCK:
        for conv_id, state in list(CONVERSATIONS.items()):
            created_time = state.created_at
            if created_time.tzinfo is None:
                created_time = created_time.replace(tzinfo=timezone.utc)
            session_end = created_time + timedelta(hours=CONVERSATION_SESSION_DURATION_HOURS)

            if not state.ended and now >= session_end:
                state.ended = True
                state.ended_reason = "session_timeout"
                target_key = state.user_key or state.client_ip
                USER_COOLDOWNS[target_key] = session_end
                del CONVERSATIONS[conv_id]
                evicted_count += 1
                logger.info(
                    f"Evicted expired 1-hour session '{conv_id}' for user '{target_key}' "
                    f"(cooldown until {session_end + timedelta(hours=USER_COOLDOWN_HOURS)})"
                )

        # Prune expired cooldown entries
        if USER_COOLDOWN_HOURS > 0:
            cooldown_cutoff = now - timedelta(hours=USER_COOLDOWN_HOURS)
            for uk, last_ended in list(USER_COOLDOWNS.items()):
                if last_ended.tzinfo is None:
                    last_ended = last_ended.replace(tzinfo=timezone.utc)
                if last_ended < cooldown_cutoff:
                    del USER_COOLDOWNS[uk]
                    logger.debug(f"Pruned expired cooldown for user '{uk}'")
        else:
            USER_COOLDOWNS.clear()

        # Prune stale daily token records older than today
        today_str = _get_today_utc_str()
        for uk, rec in list(USER_DAILY_TOKENS.items()):
            if rec.get("date") != today_str:
                del USER_DAILY_TOKENS[uk]

    return evicted_count


def create_conversation(client_ip: str, user_key: Optional[str] = None) -> ConversationState:
    """Initializes and registers a new ConversationState with a 1-hour session window."""
    conv_id = str(uuid.uuid4())
    now = _utcnow()
    state = ConversationState(
        conversation_id=conv_id,
        client_ip=client_ip,
        user_key=user_key or client_ip,
        messages=[],
        tokens_used=0,
        created_at=now,
        last_activity=now,
        ended=False,
    )
    with _STATE_LOCK:
        CONVERSATIONS[conv_id] = state
    return state


def get_conversation(conversation_id: str) -> Optional[ConversationState]:
    """Retrieves conversation state by ID if it exists and has not ended or expired."""
    with _STATE_LOCK:
        state = CONVERSATIONS.get(conversation_id)
        if state and not state.ended:
            if is_session_expired(state):
                state.ended = True
                state.ended_reason = "session_timeout"
                target_key = state.user_key or state.client_ip
                created_time = state.created_at
                if created_time.tzinfo is None:
                    created_time = created_time.replace(tzinfo=timezone.utc)
                USER_COOLDOWNS[target_key] = created_time + timedelta(hours=CONVERSATION_SESSION_DURATION_HOURS)
                return None
            return state
        return None


def touch_conversation(conversation_id: str) -> None:
    """Updates last_activity timestamp without modifying message history (FR-13)."""
    with _STATE_LOCK:
        state = CONVERSATIONS.get(conversation_id)
        if state and not state.ended:
            state.last_activity = _utcnow()


def record_turn(conversation_id: str, user_query: str, assistant_answer: str, turn_tokens: int = 0) -> None:
    """
    Appends a completed user query and assistant response turn to server-held state (FR-5).
    Updates cumulative tokens_used and refreshes last_activity.
    """
    with _STATE_LOCK:
        state = CONVERSATIONS.get(conversation_id)
        if state and not state.ended:
            state.messages.append({"role": "user", "content": user_query})
            state.messages.append({"role": "assistant", "content": assistant_answer})
            state.tokens_used += max(0, turn_tokens)
            state.last_activity = _utcnow()


def end_conversation(conversation_id: str, reason: str, end_time: Optional[datetime] = None) -> None:
    """
    Marks a conversation as ended, starts the user's 2-hour cooldown clock, and removes it from active conversations (FR-8, FR-10).
    """
    now = _utcnow()
    with _STATE_LOCK:
        state = CONVERSATIONS.pop(conversation_id, None)
        if state:
            state.ended = True
            state.ended_reason = reason
            state.last_activity = now
            target_key = state.user_key or state.client_ip

            if reason == "session_timeout":
                created_time = state.created_at
                if created_time.tzinfo is None:
                    created_time = created_time.replace(tzinfo=timezone.utc)
                cooldown_anchor = created_time + timedelta(hours=CONVERSATION_SESSION_DURATION_HOURS)
            else:
                cooldown_anchor = end_time or now

            USER_COOLDOWNS[target_key] = cooldown_anchor
            logger.info(
                f"Conversation '{conversation_id}' ended ({reason}) for user '{target_key}' "
                f"(cooldown anchored at {cooldown_anchor})"
            )


def reset_conversation_stores() -> None:
    """Clears all conversation, user cooldown, and user quota stores (primarily for unit test isolation)."""
    with _STATE_LOCK:
        CONVERSATIONS.clear()
        USER_COOLDOWNS.clear()
        USER_DAILY_TOKENS.clear()
