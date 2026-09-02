"""
Guardrails configuration and constants for TerraFlux.
All guardrail limits (operational, content, topic) live here in one place.
"""

MAX_ITERATIONS = 6
MAX_CHILD_REGIONS = 40
DEFAULT_TOOL_TIMEOUT_SECONDS = 60
COMPARE_TRENDS_TIMEOUT_SECONDS = 180
TOPIC_CHECK_TIMEOUT_SECONDS = 3
TOPIC_CHECK_FAIL_OPEN = True
LLM_RPM_LIMIT = 15
LLM_RPD_WARNING_THRESHOLD = 800  # 80% of the 1,000 RPD ceiling
LLM_RPD_LIMIT = 1000

# Uniform block message for any content flagged by topic guard (FR-7, FR-11)
BLOCK_MESSAGE = (
    "This assistant is focused on climate and geospatial analysis — I'm not able to help with that request. "
    "Happy to help if you've got a question about regional climate data, boundaries, or trends."
)

# Feature 7: Conversational Memory, Session Duration & User Quotas (TF-SDD-F07 v4)
CONVERSATION_TOKEN_LIMIT = 200_000
CONVERSATION_TOKEN_SAFETY_MARGIN = 2_000
DAILY_USER_TOKEN_LIMIT = 200_000
CONVERSATION_SESSION_DURATION_HOURS = 1  # 1-hour dedicated wall-clock session window
USER_COOLDOWN_HOURS = 2                  # 2-hour rate limit cooldown

# Backwards-compatibility aliases
CONVERSATION_INACTIVITY_TIMEOUT_MINUTES = 60
IP_CONVERSATION_COOLDOWN_HOURS = USER_COOLDOWN_HOURS


