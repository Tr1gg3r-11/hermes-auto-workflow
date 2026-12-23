"""Learning progress persisted outside the conversation's cached prompt."""

import logging
import time
from pathlib import Path
from typing import Callable

from hermes_ext.storage import append_json

logger = logging.getLogger(__name__)


def session_learning_notifier(turn, agent) -> Callable | None:
    """Capture the local session, not its temporary execution or a cached agent's next turn."""
    owner = getattr(turn, "_approval_owner", None)
    if owner is None:
        return None
    authority, session_id, _generation = owner
    live = authority.sessions.get(session_id)
    stream = getattr(live, "event_stream", None)
    if stream is None:
        return None
    muted = bool(getattr(agent, "suppress_status_output", False)
                 or getattr(agent, "_mute_notification_reply", False)
                 or getattr(getattr(turn, "_ctx", None), "mute_notification_reply", False))

    def notify(message: str) -> None:
        # Learning outlives run_conversation. Never revive a retired/replaced session or stamp
        # this completion with the next turn's execution identity. SessionEvents also keeps
        # these display-only messages in its bounded reconnect replay, outside model history.
        if (muted or getattr(authority, "retired", False)
                or authority.sessions.get(session_id) is not live
                or session_id in getattr(authority, "retired_local", ())):
            return
        stream.publish(session_id, {"kind": "lifecycle", "text": str(message)},
                       event_type="status.update", execution={})

    return notify


def emit_event(home: Path, kind: str, message: str, *, skill: str = "", notify: Callable | None = None) -> None:
    try:
        append_json(home / "traces" / "learning_events.jsonl", {
            "timestamp": time.time(), "kind": kind, "skill": skill, "message": message,
        })
    except OSError:
        logger.warning("Could not persist learning status", exc_info=True)
    if notify is not None:
        try:
            notify(message)
        except Exception:
            logger.warning("Learning status callback failed", exc_info=True)
