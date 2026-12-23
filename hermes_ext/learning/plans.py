"""Validated routing contracts inferred from observed workflows."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from hermes_ext.learning.observations import context_dependent, snapshot_text
from hermes_ext.replay import ReplayCase, template_pattern


def _valid_value(value: str, kind: str) -> bool:
    try:
        checks = {
            "integer": lambda: re.fullmatch(r"[+-]?\d+", value) is not None,
            "number": lambda: math.isfinite(float(value)),
            "json_array": lambda: isinstance(json.loads(value), list),
            "json_object": lambda: isinstance(json.loads(value), dict),
            "path": lambda: bool(value.strip()) and len(value) < 4096,
            "text": lambda: bool(value.strip()) and len(value) <= 32000,
        }
        return checks[kind]()
    except (ValueError, KeyError, OverflowError):
        return False


@dataclass(frozen=True)
class WorkflowPlan:
    templates: tuple[str, ...]
    parameters: dict[str, str]
    file_parameters: tuple[str, ...]
    output_kind: str
    engine: str = "script"

    @classmethod
    def parse(cls, raw: dict) -> "WorkflowPlan":
        engine = raw.get("engine", "script")
        required = ("eligible", "context_free") if engine == "workflow" else ("eligible", "read_only", "context_free")
        if engine not in {"script", "workflow"} or not all(raw.get(key) is True for key in required):
            raise ValueError(str(raw.get("reason", "Workflow requires native reasoning or side effects")))
        templates, parameters = raw.get("templates"), raw.get("parameters", {})
        files, output = raw.get("file_parameters", []), raw.get("output_kind", "text")
        if (not isinstance(templates, list) or not 1 <= len(templates) <= 4 or
                not all(isinstance(t, str) for t in templates) or not isinstance(parameters, dict)):
            raise ValueError("Discovery must return one to four literal route templates")
        if output not in {"text", "integer", "number", "json_array", "json_object"}:
            raise ValueError("Unsupported output contract")
        for template in templates:
            pattern = template_pattern(template)
            if set(pattern.groupindex) != set(parameters):
                raise ValueError("Every template must declare the same typed parameters")
        allowed = {"integer", "number", "json_array", "json_object", "path", "text"}
        if any(kind not in allowed for kind in parameters.values()):
            raise ValueError("Unknown parameter type")
        if not isinstance(files, list) or any(parameters.get(name) != "path" for name in files):
            raise ValueError("File parameters must be named path slots")
        if engine == "script" and {name for name, kind in parameters.items() if kind == "path"} != set(files):
            raise ValueError("Every path slot must have a captured input file")
        return cls(tuple(templates), dict(parameters), tuple(files), output, engine)

    def match(self, query: str) -> dict[str, str] | None:
        if context_dependent(query):
            return None
        hits = []
        for template in self.templates:
            match = template_pattern(template).fullmatch(query)
            if match and all(_valid_value(value, self.parameters[name]) for name, value in match.groupdict().items()):
                hits.append(match.groupdict())
        if not hits or any(hit != hits[0] for hit in hits[1:]):
            return None
        return hits[0]

    def to_route(self) -> dict:
        return {"automatic": True, "context_free": True, "engine": self.engine, "templates": list(self.templates),
                "parameters": self.parameters, "file_parameters": list(self.file_parameters),
                "output_kind": self.output_kind}


def plan_from_receipt(receipt: dict) -> WorkflowPlan:
    return WorkflowPlan.parse({**receipt, "eligible": True, "read_only": True})


def _source_path(row: dict, value: str) -> str:
    return row.get("input_aliases", {}).get(value, value)


def build_cases(plan: WorkflowPlan, rows: list[dict]) -> tuple[list[ReplayCase], dict]:
    cases, roots = [], {name: set() for name in plan.file_parameters}
    bindings = {name: f"inputs/{index}.txt" for index, name in enumerate(plan.file_parameters)}
    for index, row in enumerate(rows):
        values = plan.match(row["user_query"])
        if values is None:
            raise ValueError("Inferred route does not match all observed tasks, including the holdout")
        files, covered = {}, set()
        for name, key in bindings.items():
            source = _source_path(row, values[name])
            if source not in row.get("input_files", {}):
                raise ValueError("File input was not captured during its native task")
            roots[name].add(str(Path(source).parent))
            files[key] = row["input_files"][source]
            covered.add(source)
        if covered != set(row.get("input_files", {})):
            raise ValueError("The inferred route does not account for every captured file")
        case = ReplayCase(row["user_query"], row["final_response"], files,
                          holdout=index == len(rows) - 1, source_task_id=row["task_id"])
        ReplayCase.parse(case.__dict__)
        cases.append(case)
    route = {**plan.to_route(), "input_bindings": bindings,
             "input_roots": {name: sorted(paths) for name, paths in roots.items()},
             "oracle": "native-history", "holdout_task_ids": [rows[-1]["task_id"]]}
    return cases, route


def runtime_inputs(receipt: dict, query: str, cwd: Path) -> ReplayCase:
    plan = plan_from_receipt(receipt)
    values = plan.match(query)
    if values is None:
        raise ValueError("Query does not satisfy the typed route")
    files = {}
    for name, key in receipt.get("input_bindings", {}).items():
        path = Path(values[name]).expanduser()
        path = (path if path.is_absolute() else cwd / path).resolve(strict=True)
        roots = [Path(root).resolve() for root in receipt["input_roots"][name]]
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError("Input path is outside the observed workflow's directories")
        files[key] = snapshot_text(path)
    return ReplayCase(query, "", files)


def normalize_output(receipt: dict, output: str) -> str:
    text = output.strip()
    if receipt.get("output_kind") in {"json_array", "json_object"}:
        # Native models often wrap otherwise valid JSON in one Markdown fence. Accept only
        # the whole fenced document, never prose, multiple blocks or another language.
        fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            return fenced.group(1).strip()
    return text


def output_matches(receipt: dict, output: str) -> bool:
    return _valid_value(normalize_output(receipt, output), receipt.get("output_kind", "text"))
