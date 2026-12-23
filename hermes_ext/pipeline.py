"""Profile-local background discovery and distillation."""

import json
import logging
import threading
from pathlib import Path

from agent.memory_provider import spawn_context_thread
from hermes_ext.config import ExtensionConfig
from hermes_ext.distiller import SkillDistiller
from hermes_ext.miner import find_distillation_candidates
from hermes_ext.learning.automation import learn_automatically
from hermes_ext.registry import receipt_path, validate_skill_name
from hermes_ext.replay import ReplayCase, template_pattern
from hermes_ext.storage import write_json
from tools.skill_usage import skill_file_lock

logger = logging.getLogger(__name__)
_RUNNING: set[Path] = set()
_PENDING: set[Path] = set()
_LOCK = threading.Lock()


def register_job(cfg: ExtensionConfig, name: str, template: str, signature: str, cases: list[dict]) -> dict:
    validate_skill_name(name)
    template_pattern(template)
    for row in cases:
        ReplayCase.parse(row)
    path = cfg.home / "distillation_jobs" / f"{name}.json"
    write_json(path, {"name": name, "template": template, "signature": signature, "cases": cases})
    return {"success": True, "job": str(path)}


def _run_job(cfg: ExtensionConfig, job: dict, candidates: dict) -> dict:
    name = validate_skill_name(job["name"])
    pattern = template_pattern(job["template"])
    rows = [row for row in candidates.get(job["signature"], [])
            if pattern.fullmatch(row.get("user_query", ""))]
    receipt = receipt_path(cfg.home, name)
    if receipt.exists() and json.loads(receipt.read_text()).get("active"):
        return {"name": name, "skipped": "already active"}
    if len(rows) < cfg.min_hits:
        return {"name": name, "skipped": "insufficient consecutive successful examples"}
    marker = cfg.home / "distillation_jobs" / "attempts" / f"{name}.json"
    ids = [row["task_id"] for row in rows]
    if marker.exists() and json.loads(marker.read_text()).get("task_ids") == ids:
        return {"name": name, "skipped": "these examples have already been attempted"}
    write_json(marker, {"task_ids": ids, "status": "running"})
    cases = [ReplayCase.parse(row) for row in job["cases"]]
    result = SkillDistiller(cfg).distill(name, rows, cases, job["template"])
    write_json(marker, {"task_ids": ids, "result": result})
    return {"name": name, **result}


def run_pipeline(cfg: ExtensionConfig, notify=None) -> dict:
    if cfg.mode != "full":
        return {"success": False, "error": "Distillation pipeline requires full mode"}
    directory = cfg.home / "distillation_jobs"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    results = []
    with skill_file_lock(directory / ".pipeline.lock"):
        if cfg.auto_discover:
            results.extend(learn_automatically(cfg, notify))
        candidates = find_distillation_candidates(cfg.trace_path, cfg.min_hits)
        for path in sorted(directory.glob("*.json")):
            try:
                results.append(_run_job(cfg, json.loads(path.read_text()), candidates))
            except Exception as exc:
                logger.exception("Registered distillation job failed: %s", path.name)
                results.append({"name": path.stem, "success": False, "error": str(exc)})
    write_json(directory / "attempts" / "last-run.json", results)
    return {"success": all(row.get("success", True) for row in results), "jobs": results}


def _background_run(cfg: ExtensionConfig, notify=None) -> None:
    try:
        while True:
            run_pipeline(cfg, notify)
            with _LOCK:
                if cfg.home not in _PENDING:
                    _RUNNING.discard(cfg.home)
                    return
                _PENDING.discard(cfg.home)
    except Exception:
        logger.exception("Background distillation failed for %s", cfg.home)
        with _LOCK:
            _RUNNING.discard(cfg.home)
            _PENDING.discard(cfg.home)


def schedule_distillation(cfg: ExtensionConfig, notify=None) -> None:
    if cfg.mode != "full" or not cfg.auto_distill:
        return
    with _LOCK:
        if cfg.home in _RUNNING:
            _PENDING.add(cfg.home)
            return
        _RUNNING.add(cfg.home)
    # Profile and secret contextvars are copied; settings and paths are captured.
    worker = spawn_context_thread(_background_run, name="hermes-ext-distillation", args=(cfg, notify))
    try:
        worker.start()
    except RuntimeError:
        with _LOCK:
            _RUNNING.discard(cfg.home)
        logger.exception("Could not start background distillation")
