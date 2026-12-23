"""Exact-template fast path, isolated execution, and native-loop fallback."""

import logging
import tempfile
from pathlib import Path
from typing import Any, Callable

from hermes_ext.config import ExtensionConfig, load_settings
from hermes_ext.events import emit_event
from hermes_ext.learning.plans import output_matches, runtime_inputs
from hermes_ext.learning.observations import local_inputs_available
from hermes_ext.registry import matching_receipts, runtime_digest, script_digest, suspend
from hermes_ext.sandbox_validator import SandboxValidator
from hermes_ext.storage import copy_runtime_skill
from hermes_ext.tracer import TurnTrace
from terminal_backends.workspace_paths import _resolve_path_for_task
from hermes_ext.workflows.runtime import finish_workflow_turn

logger = logging.getLogger(__name__)


class DistilledSkillExecutor:
    def __init__(self, config: ExtensionConfig, validator: SandboxValidator | None = None):
        self.config = config
        self.validator = validator or SandboxValidator(config)

    def try_execute(self, query: str, *, history: bool = False, cwd: Path | None = None) -> dict:
        if self.config.mode != "full":
            return {"mode": "native_llm", "output": None, "fallback": False}
        matches = matching_receipts(self.config.home, query, history=history)
        if len(matches) != 1 or matches[0].get("engine") == "workflow":
            return {"mode": "native_llm", "output": None, "fallback": False}
        receipt = matches[0]
        try:
            inputs = runtime_inputs(receipt, query, cwd or Path.cwd()) if receipt.get("automatic") else None
        except (OSError, ValueError, KeyError):
            return {"mode": "native_llm", "output": None, "fallback": True, "skill": receipt["name"]}
        return self._execute_receipt(receipt, query, inputs)

    def _execute_receipt(self, receipt: dict, query: str, inputs=None) -> dict:
        from tools.skill_manager_tool import _skill_mutation_lock
        cfg = self.config
        root = cfg.home / "skills_staging"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with _skill_mutation_lock(receipt["name"]), tempfile.TemporaryDirectory(prefix="execute-", dir=root) as tmp:
            try:
                stage = Path(tmp) / "skill"
                copy_runtime_skill(Path(receipt["skill_path"]), stage)
                if script_digest(stage / "scripts" / "distilled_run.py") != receipt["script_sha256"]:
                    raise ValueError("Script changed since its successful replay validation")
                if runtime_digest(stage) != receipt["runtime_sha256"]:
                    raise ValueError("Skill dependencies changed since their successful replay validation")
                data_dir = cfg.workspace
                if inputs is not None:
                    data_dir = Path(tmp) / "data"
                    inputs.materialize(data_dir)
                result = self.validator.replay(stage, query, data_dir=data_dir)
                if result.success and (not receipt.get("automatic") or output_matches(receipt, result.stdout)):
                    return {"mode": "distilled", "output": result.stdout.strip(), "fallback": False, "skill": receipt["name"]}
                reason = result.logs or "Output does not satisfy the validated output contract"
            except (OSError, ValueError, KeyError) as exc:
                reason = str(exc)
            suspend(cfg.home, receipt, reason[:4000])
            logger.warning("Distilled skill %s suspended; continuing native loop", receipt["name"])
            return {"mode": "native_llm", "output": None, "fallback": True, "error": reason[:4000], "skill": receipt["name"]}

    def execute(self, query: str, native_runner: Callable[[str], dict]) -> dict:
        result = self.try_execute(query)
        if result["mode"] == "native_llm":
            result["output"] = native_runner(query)
        return result


def try_distilled_turn(agent: Any, query: Any, *, history: bool = False, task_id: str = "default") -> str | None:
    if not isinstance(query, str) or getattr(agent, "_interrupt_requested", False):
        return None
    trace = getattr(agent, "_hermes_ext_trace", None)
    cfg = trace.config if isinstance(trace, TurnTrace) else load_settings()
    try:
        if not local_inputs_available(task_id):
            return None
        result = DistilledSkillExecutor(cfg).try_execute(query, history=history,
                                                        cwd=Path(_resolve_path_for_task(".", task_id)))
    except (OSError, ValueError, TypeError):
        logger.warning("Distilled routing unavailable; continuing native loop", exc_info=True)
        return None
    if isinstance(trace, TurnTrace):
        trace.trajectory.mode = result["mode"]
        trace.trajectory.fallback = result["fallback"]
        trace.trajectory.skill_name = result.get("skill", "")
    if result.get("skill"):
        kind = "fallback" if result["fallback"] else "used"
        message = "脚本不适用或执行失败，已回退原生流程" if result["fallback"] else "正在复用已验证脚本"
        emit_event(cfg.home, kind, f"[自动学习] {message}：{result['skill']}",
                   skill=result["skill"], notify=getattr(agent, "_emit_status", None))
    return result["output"]


def finish_distilled_turn(agent: Any, state: Any, prelude: Any, history: Any,
                         finalize: Callable) -> dict | None:
    if prelude is not None:
        return None
    workflow = finish_workflow_turn(agent, state, history, finalize)
    if workflow.matched:
        return workflow.result
    output = try_distilled_turn(agent, state.original_user_message, history=bool(history),
                               task_id=state.effective_task_id)
    if output is None:
        return None
    state.final_response = output
    state._turn_exit_reason = "text_response(distilled)"
    return finalize(agent, state)
