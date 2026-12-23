"""Real execute_code shapes: standalone cells versus persistent-kernel inputs."""

import json

import pytest

from hermes_ext.learning.families import candidate_families
from hermes_ext.learning.observations import capture_inputs
from hermes_ext.learning.python_cells import replayable_cell, standalone_calculation
from hermes_ext.storage import append_json
from hermes_ext.tracer import Trajectory


def successful_cell(output="14\n", **changes):
    return {"status": "success", "output": output, "exit_code": 0, "tool_calls_made": 0,
            "kernel": {"mode": "session", "reused": True, "execution_count": 4},
            "stdout_truncated": False, **changes}


@pytest.mark.parametrize("code", [
    "print(sum(x**2 for x in [1, 2, 3]))",
    "numbers = [1, 2, 3]\nresult = sum(x*x for x in numbers)\nprint(result)",
    "import math\nprint(math.fsum(x*x for x in [1,2,3]))",
    "import json as j\nvalues = j.loads('[1,2,3]')\nprint(sum(v*v for v in values))",
    "from statistics import mean\nprint(mean([1, 2, 3]))",
    "print(sum(x*y for x in [1,2] for y in range(x) if y >= 0))",
])
def test_self_contained_calculations_are_eligible(code):
    assert standalone_calculation(code)
    row = Trajectory(user_query="Calculate the provided integers")
    capture_inputs(row, "execute_code", {"code": code}, json.dumps(successful_cell()), "local-task")
    assert not row.replay_block_reason
    assert row.input_files == {}


@pytest.mark.parametrize("code", [
    "print(sum(x*x for x in numbers))",  # previous kernel cell's variable
    "print(x)\nx = 1",  # defined only after reading old state
    "x = x + 1\nprint(x)",
    "print(sum(x for x in xs))",
    "print(sum(x for x in [1,2])); print(x)",  # comprehension does not leak a binding
    "print(open('data.txt').read())",
    "from tools import terminal\nterminal(command='pwd')",
    "import requests\nprint(requests.get('https://example.com'))",
    "import time\nprint(time.time())",
    "print(globals())",
    "print(eval('2+2'))",
    "import math\nprint(math.__dict__)",
    "import json\njson.dump([1], output_file)",
    "x = object_from_previous_cell\nx.write('changed')",
])
def test_context_and_external_effects_remain_native(code):
    assert not standalone_calculation(code)


@pytest.mark.parametrize("changes", [
    {"tool_calls_made": 1}, {"stdout_truncated": True}, {"exit_code": 1},
    {"status": "error"}, {"error": "failed"}, {"api_key": "hidden"},
])
def test_incomplete_or_rpc_results_cannot_seed_learning(changes):
    assert not replayable_cell({"code": "print(14)"}, successful_cell(**changes))


def test_existing_four_realistic_records_are_requalified_without_rewriting(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    for index, numbers in enumerate(([1,2,3], [2,3,4], [-1,0,5], [10,-2,0])):
        answer = str(sum(x*x for x in numbers))
        query = f"用 Python 计算整数列表的平方和：{json.dumps(numbers, separators=(',', ':'))}。最后只回复整数。"
        append_json(path, {"task_id": str(index), "user_query": query, "replay_schema": 1,
                           "mode": "native_llm", "final_success": True, "final_response": answer,
                           "replay_block_reason": "Tool execute_code is not a replayable read-only operation",
                           "steps": [{"tool_name": "execute_code", "args": {"code": f"print(sum(x**2 for x in {numbers}))"},
                                      "success": True, "output": json.dumps(successful_cell(answer + '\n'))}]})
    original = path.read_bytes()
    families = candidate_families(path)
    assert len(families) == 1
    rows = next(iter(families.values()))
    assert len(rows) == 4
    assert all(row["eligibility_rechecked"] == "standalone_execute_code" for row in rows)
    assert path.read_bytes() == original


def test_old_exclusion_does_not_override_other_failures_or_hidden_inputs(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    for index in range(4):
        append_json(path, {"task_id": str(index), "user_query": "Calculate the squares of these numbers",
                           "replay_schema": 1, "final_success": True, "final_response": "14",
                           "replay_block_reason": "Tool execute_code is not a replayable read-only operation",
                           "steps": [{"tool_name": "execute_code", "args": {"code": "print(sum(numbers))"},
                                      "success": True, "output": json.dumps(successful_cell())}]})
    assert candidate_families(path) == {}
