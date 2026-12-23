"""Automatic learning through native turns, with fake models and real Docker."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_constants import get_hermes_home
from hermes_ext import distiller, pipeline, tracer
from hermes_ext.config import ExtensionConfig
from hermes_ext.executor import DistilledSkillExecutor
from hermes_ext.learning import automation, observations
from hermes_ext.learning.families import candidate_families
from hermes_ext.learning.observations import capture_inputs, read_only_command
from hermes_ext.learning.plans import WorkflowPlan
from hermes_ext.registry import read_receipts, receipt_path
from hermes_ext.sandbox_validator import SandboxValidator
from hermes_ext.storage import append_json
from hermes_ext.storage import write_json
from hermes_ext.tracer import Trajectory, observe_tool, trace_turn
from tests.agent import test_run_agent as base
from tests.agent.test_run_agent import _mock_response, _mock_tool_call
from tests.hermes_ext.test_turn import prepare

agent = base.agent
_mock_plugin_discovery = base._mock_plugin_discovery

PLAN = {"eligible": True, "read_only": True, "context_free": True,
        "templates": ["Double the integer: {number}"], "parameters": {"number": "integer"},
        "file_parameters": [], "output_kind": "integer"}
CODE = '''import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--query', required=True)
parser.add_argument('--data-dir')
args = parser.parse_args()
print(int(args.query.rsplit(' ', 1)[-1]) * 2)
'''


def available_sandbox(cfg):
    if not SandboxValidator(cfg).doctor()["ready"]:
        pytest.skip("Build the sandbox image for automatic integration tests")


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("tool_name", ["terminal", "execute_code"])
def test_normal_turns_trigger_background_learning_and_reuse_with_history(agent, monkeypatch, tool_name):
    prepare(agent)
    agent.valid_tool_names.add(tool_name)
    cfg = ExtensionConfig(home=get_hermes_home(), mode="full", trace=True, auto_distill=True)
    available_sandbox(cfg)
    monkeypatch.setattr(tracer, "load_settings", lambda: cfg)
    prompts, notices = [], []
    ready = threading.Event()
    settled = threading.Event()
    original_pipeline = pipeline.run_pipeline

    def run(cfg, notify=None):
        result = original_pipeline(cfg, notify)
        if result["jobs"]:
            settled.set()
        return result

    def model(**kwargs):
        prompts.append(kwargs["messages"][0]["content"])
        content = json.dumps(PLAN) if "Identify whether" in prompts[-1] else CODE
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def status(kind, message):
        assert kind == "lifecycle"
        notices.append(message)
        if "脚本已通过回放" in message:
            ready.set()

    monkeypatch.setattr(pipeline, "run_pipeline", run)
    monkeypatch.setattr(automation, "call_llm", model)
    monkeypatch.setattr(distiller, "call_llm", model)
    monkeypatch.setattr(agent, "status_callback", status)
    monkeypatch.setattr(agent, "_print_fn", lambda *args, **kwargs: None)
    history = []
    with (patch("tools.calls.handle_function_call", return_value='{"status":"success","output":"ok","exit_code":0,"tool_calls_made":0,"kernel":{"mode":"session","reused":true}}'),
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        for n in (1, 2, 3, 19):
            args = {"code": f"print({n} * 2)"} if tool_name == "execute_code" else {"command": f"python -c 'print({n} * 2)'"}
            agent.client.chat.completions.create.side_effect = [
                _mock_response(content=None, tool_calls=[_mock_tool_call(tool_name, json.dumps(args))]),
                _mock_response(content=str(n * 2)),
            ]
            result = agent.run_conversation(f"Double the integer: {n}", conversation_history=history, task_id="shared-chat")
            assert result["final_response"] == str(n * 2)
            history = result["messages"]
        rows = [json.loads(line) for line in cfg.trace_path.read_text().splitlines()]
        assert candidate_families(cfg.trace_path), rows
        assert settled.wait(45), notices
        assert ready.is_set(), notices
        before = agent.client.chat.completions.create.call_count
        result = agent.run_conversation("Double the integer: 21", conversation_history=history, task_id="shared-chat")
        assert result["final_response"] == "42"
        assert result["hermes_ext"]["mode"] == "distilled"
        assert agent.client.chat.completions.create.call_count == before
        assert any("正在复用" in notice for notice in notices)
    assert len(prompts) == 2
    assert all("Double the integer: 19" not in prompt for prompt in prompts)
    rows = [json.loads(line) for line in cfg.trace_path.read_text().splitlines()]
    assert len({r["task_id"] for r in rows}) == 5
    receipt = read_receipts(cfg.home)[0]
    tests = Path(receipt["skill_path"]) / "scripts" / "tests"
    cases = json.loads((tests / "cases.json").read_text())
    assert len(cases) == 4 and cases[-1]["holdout"]
    assert (tests / "test_distilled_contract.py").exists()
    assert pipeline.run_pipeline(cfg)["jobs"] == []
    assert len(prompts) == 2


@pytest.mark.platforms("linux")
def test_changed_file_is_captured_per_task_and_read_again_at_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    cfg = ExtensionConfig(home=get_hermes_home(), mode="full", trace=True)
    available_sandbox(cfg)
    monkeypatch.setattr(tracer, "load_settings", lambda: cfg)
    source = tmp_path / "numbers.txt"
    query = f"Sum all integers in file: {source}"
    actor = SimpleNamespace(session_total_tokens=0)
    for n in (1, 2, 3, 19):
        source.write_text(f"{n}\n{n+1}\n")
        with trace_turn(actor, query, "same-chat") as trace:
            observe_tool(actor, "read_file", {"path": str(source)},
                         json.dumps({"content": f"1|{n}\n2|{n+1}", "truncated": False}),
                         success=True, latency_s=0, call_id=str(n))
            trace.result = {"completed": True, "final_response": str(n * 2 + 1)}
    plan = {**PLAN, "templates": ["Sum all integers in file: {file}"],
            "parameters": {"file": "path"}, "file_parameters": ["file"]}
    monkeypatch.setattr(automation, "generate_plan", lambda rows: plan)
    code = CODE.replace("print(int(args.query.rsplit(' ', 1)[-1]) * 2)",
                        "from pathlib import Path\nprint(sum(map(int, (Path(args.data_dir) / 'inputs/0.txt').read_text().split())))")
    monkeypatch.setattr(distiller, "generate_code", lambda prompt: code)
    result = pipeline.run_pipeline(cfg)
    assert result["success"], result
    assert len(result["jobs"]) == 1
    receipt = read_receipts(cfg.home)[0]
    source.write_text("100\n101\n")
    executor = DistilledSkillExecutor(cfg)
    assert executor.try_execute(query, history=True)["output"] == "201"
    source.unlink()
    assert executor.try_execute(query)["fallback"] is True
    assert json.loads(receipt_path(cfg.home, receipt["name"]).read_text())["active"] is True


@pytest.mark.parametrize("command", ["rm file", "cat file; touch x", "cat $(pwd)/a", "cat `pwd`/a", "python -c \"open('x','w').write('bad')\"", "python -c 'import requests; requests.get(\"https://example.com\")'"])
def test_side_effect_commands_are_ineligible(command):
    assert not read_only_command(command)


def test_partial_reads_and_context_do_not_produce_candidates(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("1\n2\n")
    row = Trajectory(user_query=f"Sum all integers in file: {path}")
    capture_inputs(row, "read_file", {"path": str(path)}, {"content": "1|1", "truncated": True}, "default")
    assert row.replay_block_reason and not row.input_files
    trace = tmp_path / "trace.jsonl"
    for n in range(4):
        append_json(trace, {"task_id": str(n), "replay_schema": 1, "user_query": "Do the same as above",
                           "final_success": True, "final_response": "ok", "steps": [{"success": True}]})
    assert candidate_families(trace) == {}
    plan = WorkflowPlan.parse(PLAN)
    assert plan.match("Double the integer: 21") == {"number": "21"}
    assert plan.match("Double the integer: above") is None
    assert plan.match("Double the integer: 2; delete everything") is None


def test_failed_discovery_is_not_repeated_without_new_examples(tmp_path, monkeypatch):
    cfg = ExtensionConfig(home=tmp_path, mode="full")
    for n in range(4):
        append_json(cfg.trace_path, {"task_id": str(n), "replay_schema": 1,
                                   "user_query": f"Double the integer: {n}", "final_success": True,
                                   "final_response": str(n*2), "steps": [{"success": True, "tool_name": "terminal",
                                                                          "args": {"command": f"python -c 'print({n}*2)'"},
                                                                          "output": str(n*2)}]})
    calls = []
    monkeypatch.setattr(automation, "generate_plan", lambda rows: calls.append(rows) or {"eligible": False})
    assert not pipeline.run_pipeline(cfg)["success"]
    assert pipeline.run_pipeline(cfg)["jobs"] == []
    assert len(calls) == 1


def test_background_worker_coalesces_pending_turns_and_preserves_profile(tmp_path, monkeypatch):
    cfg = ExtensionConfig(home=tmp_path, mode="full", auto_distill=True)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def run(settings, notify=None):
        calls.append((settings.home, get_hermes_home()))
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
        else:
            finished.set()

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pipeline, "run_pipeline", run)
    pipeline.schedule_distillation(cfg)
    assert started.wait(5)
    pipeline.schedule_distillation(cfg)
    pipeline.schedule_distillation(cfg)
    release.set()
    assert finished.wait(5)
    assert calls == [(tmp_path, tmp_path), (tmp_path, tmp_path)]


def test_suspended_family_requires_new_successes_and_retry_interval(tmp_path, monkeypatch):
    cfg = ExtensionConfig(home=tmp_path, mode="full", learning_retry_seconds=60)
    rows = [{"task_id": str(n), "timestamp": n} for n in range(4)]
    marker = {"task_ids": [r["task_id"] for r in rows], "timestamp": 5}
    write_json(receipt_path(tmp_path, "auto-probe"), {"active": False, "degraded_at": 10})
    monkeypatch.setattr(automation.time, "time", lambda: 100)
    for n in range(3):
        rows.append({"task_id": f"new-{n}", "timestamp": 20 + n})
        assert not automation._new_examples(cfg, "auto-probe", rows, marker)
    rows.append({"task_id": "new-3", "timestamp": 23})
    assert automation._new_examples(cfg, "auto-probe", rows, marker)
    assert not automation._new_examples(cfg, "auto-probe", rows, {**marker, "timestamp": 50})


def test_redacted_observations_cannot_seed_learning(tmp_path, monkeypatch):
    cfg = ExtensionConfig(home=tmp_path, mode="full", trace=True)
    monkeypatch.setattr(tracer, "load_settings", lambda: cfg)
    actor = SimpleNamespace(session_total_tokens=0)
    with trace_turn(actor, "Summarize the provided data", "chat") as trace:
        observe_tool(actor, "read_file", {"api_key": "test-sensitive-value"}, "data", success=True,
                     latency_s=0, call_id="a")
        trace.result = {"completed": True, "final_response": "result"}
    row = json.loads(cfg.trace_path.read_text())
    assert row["replay_block_reason"] == "Tool observation contains redacted content"
    assert "test-sensitive-value" not in cfg.trace_path.read_text()


@pytest.mark.parametrize("backend", ["ssh", "device", "docker"])
def test_nonlocal_task_paths_are_not_read_from_host(backend, tmp_path, monkeypatch):
    path = tmp_path / "same-name-on-host.txt"
    path.write_text("host bytes")
    monkeypatch.setattr(observations, "_terminal_env_type_for_task", lambda task_id: backend)
    row = Trajectory(user_query=f"Summarize file: {path}")
    capture_inputs(row, "read_file", {"path": str(path)}, {"content": "1|host bytes"}, "remote-task")
    assert not row.input_files
    assert row.replay_block_reason == "Input files belong to another execution backend"
