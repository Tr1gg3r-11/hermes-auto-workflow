"""Bounded, local repetition detection before any model request is considered."""

import hashlib
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from hermes_ext.learning.observations import context_dependent
from hermes_ext.learning.python_cells import requalify_legacy_cell
from hermes_ext.workflows.contracts import workflow_eligible


def read_recent(path: Path, max_bytes: int = 16 * 1024 * 1024) -> list[dict]:
    if not path.exists():
        return []
    with path.open("rb") as stream:
        stream.seek(0, 2)
        start = max(0, stream.tell() - max_bytes)
        stream.seek(start)
        if start:
            stream.readline()
        lines = stream.read(max_bytes).splitlines()[-2000:]
    rows = []
    for line in lines:
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
        except (ValueError, UnicodeError):
            continue
    return rows


def query_shape(query: str) -> str:
    query = re.sub(r"\[[^\[\]]*\]|\{[^{}]*\}", " <data> ", query)
    query = re.sub(r"(?:/[\w.~-]+){2,}|[A-Za-z]:[\\/][^\s，。；]+", " <path> ", query)
    query = re.sub(r"(?:\"[^\"]*\"|'[^']*')", " <text> ", query)
    query = re.sub(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)", " <number> ", query)
    return re.sub(r"\s+", " ", query).strip().lower()


def family_key(shape: str) -> str:
    return "auto-" + hashlib.sha256(shape.encode()).hexdigest()[:16]


def candidate_families(trace_path: Path, minimum: int = 4, *, workflow: bool = False) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in read_recent(trace_path):
        row = requalify_legacy_cell(row)
        query = row.get("user_query")
        if (not isinstance(query, str) or not row.get("replay_schema") or row.get("mode") == "distilled"
                or context_dependent(query) or not row.get("steps")):
            continue
        shape = query_shape(query)
        if len(shape) < 6:
            continue
        key = next((old for old in groups if old == shape or
                    SequenceMatcher(None, old, shape, autojunk=False).ratio() >= 0.82), shape)
        replayable = workflow_eligible(row) if workflow else (not row.get("replay_block_reason")
                      and all(step.get("success") is True for step in row["steps"]))
        ok = row.get("final_success") is True and not row.get("truncated") and row.get("final_response") and replayable
        if not ok:
            groups[key].clear()
        else:
            groups[key].append(row)
            groups[key] = groups[key][-max(12, minimum):]
    return {family_key(shape): rows for shape, rows in groups.items()
            if len({row["task_id"] for row in rows}) >= minimum}
