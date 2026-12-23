"""CLI entry point: python -m hermes_ext."""

import argparse
import json
from pathlib import Path

from hermes_cli.config import load_env
from hermes_ext.config import load_settings
from hermes_ext.distiller import SkillDistiller
from hermes_ext.miner import find_distillation_candidates
from hermes_ext.learning.families import candidate_families, read_recent
from hermes_ext.learning.python_cells import requalify_legacy_cell
from hermes_ext.workflows.contracts import workflow_eligible
from hermes_ext.registry import read_receipts
from hermes_ext.pipeline import register_job, run_pipeline
from hermes_ext.replay import ReplayCase
from hermes_ext.sandbox_validator import SandboxValidator


def _doctor(args, cfg):
    return {**SandboxValidator(cfg).doctor(), "mode": cfg.mode, "home": str(cfg.home)}


def _mine(args, cfg):
    return find_distillation_candidates(args.traces or cfg.trace_path, cfg.min_hits)


def _status(args, cfg):
    return {"mode": cfg.mode, "auto_distill": cfg.auto_distill, "auto_discover": cfg.auto_discover,
            "workflow_distill": cfg.workflow_distill,
            "minimum_samples": cfg.min_hits + 1,
            "active_skills": [{"name": r["name"], "path": r["skill_path"],
                               "automatic": r.get("automatic", False), "engine": r.get("engine", "script")}
                              for r in read_receipts(cfg.home)],
            "candidate_families": {name: len(rows) for name, rows in
                                   candidate_families(cfg.trace_path, cfg.min_hits + 1, workflow=cfg.workflow_distill).items()},
            "recent_events": read_recent(cfg.home / "traces" / "learning_events.jsonl")[-20:],
            "recent_tasks": [_task_status(row) for row in read_recent(cfg.trace_path)[-8:]]}


def _task_status(row):
    checked = requalify_legacy_cell(row)
    return {"task_id": row["task_id"], "query": row.get("user_query", ""),
            "tools": [step.get("tool_name") for step in row.get("steps", [])],
            "final_success": row.get("final_success", False),
            "replay_block_reason": checked.get("replay_block_reason", ""),
            "workflow_eligible": workflow_eligible(checked),
            "eligibility_rechecked": checked.get("eligibility_rechecked", "")}


def _validate(args, cfg):
    result = SandboxValidator(cfg).validate(args.directory)
    return {"success": result.success, "logs": result.logs}


def _execute(args, cfg):
    from run_agent import AIAgent
    return AIAgent().run_conversation(args.query)


def _distill(args, cfg):
    candidates = find_distillation_candidates(args.traces or cfg.trace_path, cfg.min_hits)
    cases = [ReplayCase.parse(row) for row in json.loads(args.cases.read_text(encoding="utf-8"))]
    return SkillDistiller(cfg).distill(args.name, candidates.get(args.signature, []), cases, args.template)


def _register(args, cfg):
    return register_job(cfg, args.name, args.template, args.signature,
                        json.loads(args.cases.read_text(encoding="utf-8")))


_COMMANDS = {"doctor": _doctor, "status": _status, "mine": _mine, "validate": _validate, "execute": _execute,
             "distill": _distill, "register-job": _register, "pipeline": lambda args, cfg: run_pipeline(cfg)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    commands.add_parser("status")
    commands.add_parser("pipeline")
    mine = commands.add_parser("mine")
    mine.add_argument("--traces", type=Path)
    for command in ("distill", "register-job"):
        child = commands.add_parser(command)
        child.add_argument("name")
        child.add_argument("--template", required=True)
        child.add_argument("--cases", type=Path, required=True)
        child.add_argument("--signature", required=True)
        child.add_argument("--traces", type=Path)
    validate = commands.add_parser("validate")
    validate.add_argument("directory", type=Path)
    execute = commands.add_parser("execute")
    execute.add_argument("query")
    args = parser.parse_args()
    load_env()
    result = _COMMANDS[args.command](args, load_settings())
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 1 if result.get("success") is False or result.get("ready") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
