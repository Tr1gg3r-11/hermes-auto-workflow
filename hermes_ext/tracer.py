"""One trace per admitted turn, including failure exits and token deltas."""

import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from hermes_ext.config import ExtensionConfig, load_settings
from hermes_ext.admission import repair_budget
from hermes_ext.pipeline import schedule_distillation
from hermes_ext.learning.observations import capture_inputs, context_dependent
from hermes_ext.redaction import redact
from hermes_ext.miner import find_distillation_candidates
from hermes_ext.storage import append_json, write_json

logger = logging.getLogger(__name__)


@dataclass
class ToolStep:
    tool_name: str
    args: dict
    output: str
    success: bool
    latency_ms: float
    call_id: str = ""


@dataclass
class Trajectory:
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    session_task_id: str = ""
    user_query: str = ""
    steps: list[ToolStep] = field(default_factory=list)
    total_tokens: int = 0
    final_success: bool = False
    final_response: str = ""
    timestamp: float = field(default_factory=time.time)
    latency_ms: float = 0
    mode: str = "native_llm"
    fallback: bool = False
    truncated: bool = False
    replay_schema: int = 1
    input_files: dict[str, str] = field(default_factory=dict)
    input_aliases: dict[str, str] = field(default_factory=dict)
    replay_block_reason: str = ""
    workflow_block_reason: str = ""
    skill_name: str = ""

    def tool_signature(self) -> str:
        return " -> ".join(step.tool_name for step in self.steps)


@dataclass
class TurnTrace:
    config: ExtensionConfig
    trajectory: Trajectory
    result: dict | None = None
    attempts: dict[str, int] = field(default_factory=dict)


def observe_tool(agent: Any, name: str, args: dict, output: Any, *, success: bool,
                 latency_s: float, call_id: str, task_id: str = "default") -> None:
    trace = getattr(agent, "_hermes_ext_trace", None)
    if not isinstance(trace, TurnTrace):
        return
    try:
        row = trace.trajectory
        if len(row.steps) >= 200 or any(step.call_id == call_id for step in row.steps):
            row.truncated = row.truncated or len(row.steps) >= 200
            return
        safe_args = redact(args)
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
        if safe_args != args or redact(text) != text:
            row.replay_block_reason = "Tool observation contains redacted content"
            row.workflow_block_reason = row.replay_block_reason
        text = redact(text)
        limit = trace.config.max_trace_chars
        if len(text) > limit or len(json.dumps(safe_args)) > limit:
            row.truncated = True
            safe_args = {"_truncated": True}
        row.steps.append(ToolStep(name, safe_args, text[:limit], success, latency_s * 1000, call_id))
        if success and not row.truncated and not row.replay_block_reason:
            try:
                capture_inputs(row, name, args, output, task_id)
            except (OSError, ValueError, TypeError, SyntaxError):
                row.replay_block_reason = "Input snapshot could not be captured reliably"
    except (TypeError, ValueError, OSError):
        logger.warning("Could not record extension tool observation", exc_info=True)


def _finish(trace: TurnTrace, agent: Any, initial_tokens: int, started: float) -> None:
    row, result = trace.trajectory, trace.result or {}
    row.total_tokens = max(0, int(getattr(agent, "session_total_tokens", 0) or 0) - initial_tokens)
    row.latency_ms = (time.perf_counter() - started) * 1000
    row.final_success = (result.get("completed") is True and not any(
        result.get(key) for key in ("failed", "interrupted", "partial", "error")))
    text = str(redact(result.get("final_response") or ""))
    if text != str(result.get("final_response") or ""):
        row.replay_block_reason = "Final answer contains redacted content"
        row.workflow_block_reason = row.replay_block_reason
    row.truncated |= len(text) > trace.config.max_trace_chars
    row.final_response = text[:trace.config.max_trace_chars]
    if isinstance(trace.result, dict):
        trace.result["hermes_ext"] = {
            "mode": row.mode, "fallback": row.fallback, "tokens": row.total_tokens,
            "task_id": row.task_id,
            "skill": row.skill_name,
        }
    append_json(trace.config.trace_path, asdict(row))
    if trace.config.mode == "full":
        candidates = find_distillation_candidates(trace.config.trace_path, trace.config.min_hits)
        write_json(trace.config.home / "traces" / "candidates.json", {
            sig: {"hits": len(rows), "task_ids": [r["task_id"] for r in rows]}
            for sig, rows in candidates.items()
        })
        notify = getattr(agent, "_hermes_ext_learning_notify", None) or getattr(agent, "_emit_status", None)
        schedule_distillation(trace.config, notify=notify)


@contextmanager
def trace_turn(agent: Any, user_query: Any, task_id: str | None) -> Iterator[TurnTrace | None]:
    cfg = load_settings()
    if not cfg.trace and cfg.mode == "baseline":
        yield None
        return
    query = user_query if isinstance(user_query, str) else json.dumps(user_query, default=str)
    row = Trajectory(session_task_id=task_id or "",
                     user_query=redact(query)[:cfg.max_trace_chars],
                     truncated=len(query) > cfg.max_trace_chars)
    if not isinstance(user_query, str) or context_dependent(query) or redact(query) != query:
        row.replay_block_reason = "Task depends on conversation context or non-text inputs"
        row.workflow_block_reason = row.replay_block_reason
    trace = TurnTrace(cfg, row)
    previous = getattr(agent, "_hermes_ext_trace", None)
    agent._hermes_ext_trace = trace
    initial_tokens = int(getattr(agent, "session_total_tokens", 0) or 0)
    started = time.perf_counter()
    try:
        with repair_budget():
            yield trace
    finally:
        agent._hermes_ext_trace = previous
        try:
            _finish(trace, agent, initial_tokens, started)
        except (OSError, ValueError, TypeError):
            logger.warning("Could not save extension trajectory", exc_info=True)
