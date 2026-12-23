"""Historical tool interactions are replay oracles, never live validation actions."""

import ast
import json
import shlex
from dataclasses import asdict, dataclass

from hermes_ext.learning.observations import context_dependent
from hermes_ext.redaction import redact


def workflow_eligible(row: dict) -> bool:
    if not row.get("replay_schema") or not row.get("steps") or row.get("truncated"):
        return False
    if row.get("workflow_block_reason") or context_dependent(row.get("user_query", "")):
        return False
    if "redacted" in str(row.get("replay_block_reason", "")).lower():
        return False
    # Legacy snapshots may be incomplete for a stand-alone script; a tool workflow
    # replays the observed calls instead and reads fresh data through those tools.
    steps = row["steps"]
    return (len(steps) <= 100 and all(isinstance(s.get("args"), dict) and isinstance(s.get("output"), str)
            and isinstance(s.get("tool_name"), str) for s in steps)
            and "<redacted>" not in json.dumps(steps, ensure_ascii=False)
            and redact(steps) == steps)


def canonical_args(name: str, args: dict) -> dict:
    result = dict(args)
    try:
        if name == "execute_code" and isinstance(result.get("code"), str):
            result["code"] = ast.dump(ast.parse(result["code"]), include_attributes=False)
        elif name == "terminal" and isinstance(result.get("command"), str):
            words = shlex.split(result["command"])
            if len(words) == 3 and words[0] in {"python", "python3"} and words[1] == "-c":
                result["command"] = ["python", "-c", ast.dump(ast.parse(words[2]), include_attributes=False)]
            else:
                result["command"] = words
    except (ValueError, SyntaxError):
        return dict(args)
    return result


def answers_equal(actual: str, expected: str) -> bool:
    try:
        return json.dumps(json.loads(actual), sort_keys=True) == json.dumps(json.loads(expected), sort_keys=True)
    except (ValueError, TypeError):
        return actual.strip() == expected.strip()


@dataclass(frozen=True)
class WorkflowCase:
    query: str
    expected_stdout: str
    steps: list[dict]
    source_task_id: str
    holdout: bool = False

    @classmethod
    def from_row(cls, row: dict, *, holdout: bool = False) -> "WorkflowCase":
        if not workflow_eligible(row) or row.get("final_success") is not True:
            raise ValueError("Workflow case requires a complete, successful, sanitized native trajectory")
        steps = [{key: step[key] for key in ("tool_name", "args", "output", "success")} for step in row["steps"]]
        case = cls(row["user_query"], row["final_response"], steps, row["task_id"], holdout)
        if len(json.dumps(asdict(case)).encode()) > 1024 * 1024:
            raise ValueError("Workflow fixture exceeds 1 MiB")
        return case


class ReplayTools:
    """Lives on the host: generated code cannot see future responses or answers."""

    def __init__(self, case: WorkflowCase):
        self.case = case
        self.index = 0

    def __call__(self, name: str, args: dict) -> str:
        if self.index >= len(self.case.steps):
            raise ValueError("Program requested an extra unobserved tool call")
        expected = self.case.steps[self.index]
        actual_args = json.dumps(canonical_args(name, args), sort_keys=True)
        expected_args = json.dumps(canonical_args(name, expected["args"]), sort_keys=True)
        if name != expected["tool_name"] or actual_args != expected_args:
            raise ValueError(f"Tool interaction {self.index + 1} differs from the recorded workflow")
        self.index += 1
        return expected["output"]

    def completed(self, output: str) -> bool:
        return self.index == len(self.case.steps) and answers_equal(output, self.case.expected_stdout)


def build_workflow_cases(plan, rows: list[dict]) -> tuple[list[WorkflowCase], dict]:
    if len({row["task_id"] for row in rows}) < 4:
        raise ValueError("A workflow needs three training tasks and an independent held-out task")
    if any(plan.match(row["user_query"]) is None for row in rows):
        raise ValueError("Workflow route must match the observed tasks, including the holdout")
    cases = [WorkflowCase.from_row(row, holdout=index == len(rows) - 1) for index, row in enumerate(rows)]
    route = {**plan.to_route(), "engine": "workflow", "workflow_version": 1,
             "allowed_tools": sorted({step["tool_name"] for row in rows for step in row["steps"]}),
             "oracle": "native-tool-interactions", "holdout_task_ids": [rows[-1]["task_id"]]}
    return cases, route
