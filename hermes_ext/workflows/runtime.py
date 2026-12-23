"""Execute workflows via native scripted tool rounds, preserving their transcript."""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.turn_scripted_prelude import run_scripted_prelude
from hermes_ext.config import load_settings
from hermes_ext.events import emit_event
from hermes_ext.learning.plans import normalize_output, output_matches, plan_from_receipt
from hermes_ext.redaction import redact
from hermes_ext.registry import matching_receipts, runtime_digest, script_digest, suspend
from hermes_ext.storage import copy_runtime_skill
from hermes_ext.workflows.sandbox import WorkflowSandbox

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkflowTurn:
    matched: bool
    result: dict | None = None


class _NativeStop(RuntimeError):
    def __init__(self, verdict):
        super().__init__("Native tool policy ended the turn")
        self.verdict = verdict


class NativeTools:
    def __init__(self, agent: Any, state: Any):
        self.agent, self.state = agent, state
        self.calls = 0

    def __call__(self, name: str, args: dict):
        if getattr(self.agent, "_interrupt_requested", False):
            raise ValueError("User interrupted the workflow")
        if name not in self.agent.valid_tool_names:
            raise ValueError("The tool is no longer enabled in this conversation")
        responses = []

        def step():
            response = yield "", name, args
            responses.append(response)

        self.calls += 1
        verdict = run_scripted_prelude(self.agent, self.state, step())
        if verdict is not None and verdict.action in {"return", "break"}:
            raise _NativeStop(verdict)
        if not responses or responses[0] is None:
            raise ValueError("Tool result unavailable or the user steered the workflow")
        return responses[0]


def _mark(agent, mode: str, fallback: bool, skill: str) -> None:
    trace = getattr(agent, "_hermes_ext_trace", None)
    if trace is not None:
        trace.trajectory.mode = mode
        trace.trajectory.fallback = fallback
        trace.trajectory.skill_name = skill


def _snapshot(receipt: dict, stage: Path) -> None:
    from tools.skill_manager_tool import _skill_mutation_lock

    # Release the live-skill lock before dispatching tools. The immutable private
    # copy is the runtime; a tool may legitimately update a skill during its run.
    with _skill_mutation_lock(receipt["name"]):
        copy_runtime_skill(Path(receipt["skill_path"]), stage)
        if (script_digest(stage / "scripts" / "distilled_run.py") != receipt["script_sha256"]
                or runtime_digest(stage) != receipt["runtime_sha256"]):
            raise ValueError("Workflow changed since its validated replay")


def _run_workflow(agent, state, receipt, cfg, finalize) -> WorkflowTurn:
    notify = getattr(agent, "_emit_status", None)
    name = receipt["name"]
    broker = NativeTools(agent, state)
    capabilities = set(receipt.get("allowed_tools", ()))
    if not capabilities.issubset(agent.valid_tool_names):
        _mark(agent, "native_llm", True, name)
        emit_event(cfg.home, "fallback", f"[自动学习] 当前会话缺少工作流所需工具，使用原生流程：{name}", skill=name, notify=notify)
        return WorkflowTurn(True)
    root = cfg.home / "skills_staging"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with tempfile.TemporaryDirectory(prefix="workflow-run-", dir=root) as tmp:
            stage = Path(tmp) / "skill"
            _snapshot(receipt, stage)
            params = plan_from_receipt(receipt).match(state.original_user_message)
            if params is None:
                raise ValueError("Workflow parameters no longer satisfy the validated route")
            emit_event(cfg.home, "used", f"[自动学习] 正在复用已验证工作流：{name}", skill=name, notify=notify)
            _mark(agent, "distilled", False, name)
            result = WorkflowSandbox(cfg).execute(stage, state.original_user_message, params, broker, capabilities)
            if not result.success:
                raise ValueError(result.logs or "Workflow execution failed")
            if not output_matches(receipt, result.stdout):
                raise ValueError(f"Workflow answer violates its {receipt.get('output_kind', 'text')} output contract")
        state.final_response = normalize_output(receipt, result.stdout)
        state._turn_exit_reason = "text_response(distilled-workflow)"
        return WorkflowTurn(True, finalize(agent, state))
    except _NativeStop as stop:
        _mark(agent, "native_llm", True, name)
        result = stop.verdict.result if stop.verdict.action == "return" else finalize(agent, state)
        return WorkflowTurn(True, result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = str(redact(str(exc)))[:4000]
        suspend(cfg.home, receipt, reason)
        _mark(agent, "native_llm", True, name)
        emit_event(cfg.home, "fallback", f"[自动学习] 工作流停止，保留已执行的 {broker.calls} 个工具步骤，交回原生流程：{name}",
                   skill=name, notify=notify)
        logger.warning("Workflow %s suspended: %s", name, reason)
        # No program retry and no transcript rewind: the main model sees every
        # persisted call/result and continues from the current state.
        return WorkflowTurn(True)


def finish_workflow_turn(agent, state, history, finalize) -> WorkflowTurn:
    query = state.original_user_message
    if not isinstance(query, str) or getattr(agent, "_interrupt_requested", False):
        return WorkflowTurn(False)
    trace = getattr(agent, "_hermes_ext_trace", None)
    cfg = trace.config if trace is not None else load_settings()
    if cfg.mode != "full":
        return WorkflowTurn(False)
    matches = matching_receipts(cfg.home, query, history=bool(history))
    if len(matches) != 1 or matches[0].get("engine") != "workflow":
        return WorkflowTurn(False)
    return _run_workflow(agent, state, matches[0], cfg, finalize)
