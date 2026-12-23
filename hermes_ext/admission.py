"""Stage native handlers in a context-local namespace, validate, then promote.

The native caller holds all skill mutation locks. No global monkeypatches and
no live writes occur while running handlers/tests. Existing approvals still run.
"""

import json
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from hermes_ext.config import load_settings
from hermes_ext.sandbox_validator import SandboxValidator
from hermes_ext.storage import copy_skill

logger = logging.getLogger(__name__)


@dataclass
class StagedMutation:
    paths: dict[str, Path]
    notifications: list[tuple] = field(default_factory=list)


_STAGED: ContextVar[StagedMutation | None] = ContextVar("hermes_ext_staged", default=None)
_ATTEMPTS: ContextVar[dict[str, int] | None] = ContextVar("hermes_ext_attempts", default=None)


@contextmanager
def repair_budget():
    token = _ATTEMPTS.set({})
    try:
        yield
    finally:
        _ATTEMPTS.reset(token)


def staged_path(name: str) -> Path | None:
    state = _STAGED.get()
    return state.paths.get(name) if state is not None else None


def defer_notification(args: tuple, kwargs: dict) -> bool:
    state = _STAGED.get()
    if state is None:
        return False
    state.notifications.append((args, kwargs))
    return True


def promote_many(pairs: list[tuple[Path, Path]], backup_root: Path) -> None:
    """Writer-locked directory promotion with backups and rollback on every failure.

Each rename is atomic; a multi-directory transaction is not a filesystem-wide
atomic operation. Backups survive if rollback itself fails.
"""
    moved: list[tuple[Path, Path | None]] = []
    try:
        for index, (stage, target) in enumerate(pairs):
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = backup_root / str(index) if target.exists() else None
            if backup is not None:
                os.replace(target, backup)
            moved.append((target, backup))
            os.replace(stage, target)
    except BaseException:
        for target, backup in reversed(moved):
            if target.exists():
                shutil.rmtree(target)
            if backup is not None and backup.exists():
                os.replace(backup, target)
        raise


def _resolve_targets(operations: list[dict], default_name: str) -> dict[str, Path]:
    from tools import skill_manager_tool as smt
    targets = {}
    for op in operations:
        name = op.get("name") or default_name
        if name in targets:
            continue
        found = smt._find_skill(name)
        targets[name] = found["path"] if found else smt._resolve_skill_dir(name, op.get("category"))
    real_paths = [p.resolve() for p in targets.values()]
    if len(set(real_paths)) != len(real_paths):
        raise ValueError("Multiple skill names resolve to the same target; use one name consistently")
    return targets


def _rewrite_paths(value, replacements: dict[str, str]):
    if isinstance(value, str):
        for old, new in replacements.items():
            value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {key: _rewrite_paths(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_paths(item, replacements) for item in value]
    return value


def _execute_staged(root: Path, targets: dict[str, Path], invoke: Callable[[], str], validator) -> dict:
    from tools import skill_manager_tool as smt
    state = StagedMutation({name: root / "skills" / str(i) / target.name
                            for i, (name, target) in enumerate(targets.items())})
    for name, target in targets.items():
        stage = state.paths[name]
        stage.parent.mkdir(parents=True, exist_ok=True)
        # A new skill must remain absent so the native create handler can create it.
        if target.exists():
            copy_skill(target, stage)
    token = _STAGED.set(state)
    try:
        result = json.loads(invoke())
    finally:
        _STAGED.reset(token)
    if not result.get("success"):
        return result
    for name, stage in state.paths.items():
        validation = validator.validate(stage)
        if not validation.success:
            return {"success": False, "error": f"Sandbox admission rejected {name}: {validation.logs}",
                    "sandbox_rejected": True, "staging_path": str(root),
                    "hint": "Repair the reported failure and resubmit the complete operations batch."}
    backup_root = root / "backups"
    backup_root.mkdir()
    promote_many([(state.paths[n], p) for n, p in targets.items()], backup_root)
    replacements = {str(state.paths[n]): str(p) for n, p in targets.items()}
    for args, kwargs in state.notifications:
        smt._record_success(*args, **kwargs)
    result = _rewrite_paths(result, replacements)
    result["sandbox_validated"] = True
    return result


def stage_mutation(operations: list[dict], default_name: str, invoke: Callable[[], str]) -> str | None:
    if _STAGED.get() is not None or any(op.get("action") == "delete" for op in operations):
        return None
    cfg = load_settings()
    if cfg.mode == "baseline":
        return None
    root = None
    key = "|".join(sorted({op.get("name") or default_name for op in operations}))
    attempts = _ATTEMPTS.get()
    if attempts is not None and attempts.get(key, 0) >= cfg.max_attempts:
        return json.dumps({"success": False, "error": "Sandbox repair budget exhausted for this turn",
                           "sandbox_rejected": True, "retryable": False})
    try:
        targets = _resolve_targets(operations, default_name)
        staging = cfg.home / "skills_staging"
        staging.mkdir(parents=True, exist_ok=True, mode=0o700)
        root = Path(tempfile.mkdtemp(prefix="admission-", dir=staging))
        result = _execute_staged(root, targets, invoke, SandboxValidator(cfg))
        if result.get("success"):
            shutil.rmtree(root)
            if attempts is not None:
                attempts.pop(key, None)
        elif attempts is not None:
            attempts[key] = attempts.get(key, 0) + 1
            result.update(attempt=attempts[key], max_attempts=cfg.max_attempts,
                          retryable=attempts[key] < cfg.max_attempts)
        return json.dumps(result, ensure_ascii=False)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Sandbox admission failed; staging preserved at %s", root, exc_info=True)
        return json.dumps({"success": False, "error": f"Sandbox admission failed: {exc}",
                           "staging_path": str(root), "sandbox_rejected": True})
