"""Shared trace/prompt credential redaction."""

import re
from typing import Any

from agent.redact import redact_sensitive_text

_SECRET = re.compile(r"(?i)(api[_-]?key|token|password|secret|authorization|cookie|credential)")


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): "<redacted>" if _SECRET.search(str(k)) else redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return redact_sensitive_text(value, force=True) if isinstance(value, str) else value
