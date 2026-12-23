"""Offline-oracle evaluation of fresh Hermes turns in three extension modes."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermes_cli.config import load_env
from hermes_ext.config import Mode, mode_scope
from hermes_ext.storage import write_json


def run_hermes_with_mode(query: str, mode: Mode) -> dict:
    from run_agent import AIAgent
    with mode_scope(mode):
        agent = AIAgent(quiet_mode=True, skip_memory=True, skip_context_files=True, max_iterations=12)
        result = agent.run_conversation(query)
        ext = result.get("hermes_ext", {})
        return {"output": result.get("final_response", ""), "tokens": ext.get("tokens", 0),
                "completed": result.get("completed") is True and not result.get("failed"),
                "fallback": ext.get("fallback", False), "execution_mode": ext.get("mode", "native_llm")}


def run_benchmark(mode: str, tasks_file: Path, runner: Callable = run_hermes_with_mode) -> dict:
    tasks = [json.loads(line) for line in tasks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not tasks:
        raise ValueError("Benchmark task file is empty")
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if not isinstance(task.get("expected_stdout"), str):
            raise ValueError("Every task needs an independent expected_stdout oracle")
        started = time.perf_counter()
        try:
            result = runner(task["query"], mode)
            passed = result.get("completed") is True and str(result.get("output", "")).strip() == task["expected_stdout"].strip()
        except Exception as exc:
            logging.getLogger(__name__).exception("Benchmark task %s failed", task["id"])
            result = {"tokens": 0, "fallback": False, "error": f"{type(exc).__name__}: {exc}"}
            passed = False
        rows.append({"id": task["id"], "passed": passed, "latency_s": time.perf_counter() - started,
                     **result})
    count = len(rows)
    return {"mode": mode, "tasks": count, "success": sum(int(row["passed"]) for row in rows),
            "success_rate": sum(int(row["passed"]) for row in rows) / count,
            "avg_tokens": sum(int(row.get("tokens", 0)) for row in rows) / count,
            "avg_latency_s": sum(float(row["latency_s"]) for row in rows) / count,
            "fallbacks": sum(bool(row.get("fallback")) for row in rows),
            "distilled_hits": sum(row.get("execution_mode") == "distilled" for row in rows),
            "results": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=["baseline", "sandbox_only", "full"],
                        default=["baseline", "sandbox_only", "full"])
    parser.add_argument("--tasks", type=Path, default=Path(__file__).with_name("tasks_40.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    args = parser.parse_args()
    load_env()
    reports = [run_benchmark(mode, args.tasks) for mode in args.modes]
    write_json(args.output, reports)
    for report in reports:
        print(json.dumps({key: value for key, value in report.items() if key != "results"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
