"""Normal multi-tool learning with real files, a local HTTP API and Docker.

Only model responses are fixtures. Native tool dispatch, policy, persistence,
file reads/writes, HTTP requests, generated tests and runtime RPC are exercised.
"""

import json
import shlex
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_constants import get_hermes_home
from hermes_ext import distiller, pipeline, tracer
from hermes_ext.config import ExtensionConfig, mode_scope
from hermes_ext.learning import automation
from hermes_ext.learning.families import candidate_families
from hermes_ext.learning.plans import WorkflowPlan, normalize_output, output_matches
from hermes_ext.registry import read_receipts, receipt_path, runtime_digest, script_digest
from hermes_ext.sandbox_validator import SandboxValidator
from hermes_ext.storage import append_json, write_json
from hermes_ext.workflows.contracts import ReplayTools, WorkflowCase, answers_equal, build_workflow_cases
from hermes_ext.workflows.distillation import WorkflowDistiller
from hermes_ext.workflows.sandbox import WorkflowSandbox
from tests.agent import test_run_agent as base
from tests.agent.test_run_agent import _mock_response, _mock_tool_call
from tests.hermes_ext.test_turn import prepare

agent = base.agent
_mock_plugin_discovery = base._mock_plugin_discovery

TEMPLATE = "读取 {source}，请求 {url}，将计算结果写入 {target}，只回复 JSON。"
PLAN = {"eligible": True, "context_free": True, "read_only": False, "engine": "workflow",
        "templates": [TEMPLATE], "parameters": {"source": "path", "url": "text", "target": "path"},
        "file_parameters": [], "output_kind": "json_object"}
CODE = '''import json, re, shlex
def run(query: str, params: dict, call_tool) -> str:
    response = call_tool('read_file', {'path': params['source']})
    source = json.loads(re.sub(r'(?m)^\\d+\\|', '', response['content']))
    expression = 'import urllib.request; print(urllib.request.urlopen(' + repr(params['url']) + ', timeout=5).read().decode())'
    response = call_tool('terminal', {'command': 'python3 -c ' + shlex.quote(expression)})
    if response.get('exit_code', 0) != 0:
        raise RuntimeError('API request failed')
    quote = json.loads(response['output'])
    report = {'total': source['quantity'] * quote['unit_price'], 'report': params['target']}
    content = json.dumps(report, sort_keys=True)
    response = call_tool('write_file', {'path': params['target'], 'content': content})
    if response.get('error'):
        raise RuntimeError('Report write failed')
    return content
'''


@pytest.fixture
def quote_api():
    state = {"price": 1, "calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["calls"] += 1
            body = json.dumps({"unit_price": state["price"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/price", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def require_docker(cfg):
    if not SandboxValidator(cfg).doctor()["ready"]:
        pytest.skip("Build the workflow sandbox image")


def api_command(url):
    expression = 'import urllib.request; print(urllib.request.urlopen(' + repr(url) + ', timeout=5).read().decode())'
    return 'python3 -c ' + shlex.quote(expression)


def native_responses(source, url, target, answer):
    calls = [("read_file", {"path": str(source)}), ("terminal", {"command": api_command(url)}),
             ("write_file", {"path": str(target), "content": answer})]
    return [_mock_response(content=None, tool_calls=[_mock_tool_call(name, json.dumps(args))])
            for name, args in calls] + [_mock_response(content=answer)]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fenced", [False, True])
def test_normal_file_api_write_tasks_learn_and_reuse_fresh_results(agent, tmp_path, monkeypatch, quote_api, fenced):
    prepare(agent)
    agent.valid_tool_names.update({"read_file", "terminal", "write_file"})
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    cfg = ExtensionConfig(home=get_hermes_home(), mode="full", trace=True, auto_distill=True, timeout=60)
    require_docker(cfg)
    monkeypatch.setattr(tracer, "load_settings", lambda: cfg)
    monkeypatch.setattr(automation, "generate_plan", lambda rows: dict(PLAN))
    prompts = []
    code = CODE.replace("return content", "return '```json\\n' + content + '\\n```'") if fenced else CODE
    monkeypatch.setattr(distiller, "generate_code", lambda prompt: prompts.append(prompt) or code)
    ready, settled = threading.Event(), threading.Event()
    notices = []
    original_pipeline = pipeline.run_pipeline

    def run(settings, notify=None):
        result = original_pipeline(settings, notify)
        if result["jobs"]:
            settled.set()
        return result

    def status(kind, message):
        notices.append(message)
        if "脚本已通过回放" in message:
            ready.set()

    monkeypatch.setattr(pipeline, "run_pipeline", run)
    monkeypatch.setattr(agent, "status_callback", status)
    monkeypatch.setattr(agent, "_print_fn", lambda *args, **kwargs: None)
    url, api = quote_api
    history = []
    with patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources"):
        for n in (1, 2, 3, 19):
            source, target = tmp_path / f"input-{n}.json", tmp_path / f"report-{n}.json"
            source.write_text(json.dumps({"quantity": n}))
            api["price"] = n + 10
            answer = json.dumps({"total": n * api["price"], "report": str(target)}, sort_keys=True)
            agent.client.chat.completions.create.side_effect = native_responses(source, url, target, answer)
            final_answer = f"```json\n{answer}\n```" if fenced else answer
            if fenced:
                agent.client.chat.completions.create.side_effect = (
                    native_responses(source, url, target, answer)[:-1] + [_mock_response(content=final_answer)])
            query = TEMPLATE.format(source=source, url=url, target=target)
            result = agent.run_conversation(query, conversation_history=history, task_id="workflow-chat")
            assert result["completed"] and result["final_response"] == final_answer, result
            assert json.loads(target.read_text()) == json.loads(answer)
            history = result["messages"]
        assert candidate_families(cfg.trace_path, workflow=True)
        assert settled.wait(60), notices
        assert ready.is_set(), notices
        assert api["calls"] == 4, "Validation must not reissue real API calls"
        before = agent.client.chat.completions.create.call_count
        source, target = tmp_path / "current.json", tmp_path / "current-report.json"
        source.write_text('{"quantity": 7}')
        api["price"] = 101
        result = agent.run_conversation(TEMPLATE.format(source=source, url=url, target=target),
                                        conversation_history=history, task_id="workflow-chat")
        assert result["hermes_ext"]["mode"] == "distilled", result
        assert result["hermes_ext"]["fallback"] is False
        assert result["completed"]
        assert json.loads(result["final_response"])["total"] == 707
        assert json.loads(target.read_text())["total"] == 707
        assert api["calls"] == 5
        assert agent.client.chat.completions.create.call_count == before
        assert agent._cached_system_prompt == "You are helpful."
    assert len(prompts) == 1
    assert "input-19.json" not in prompts[0]
    receipt = read_receipts(cfg.home)[0]
    assert receipt["engine"] == "workflow"
    assert set(receipt["allowed_tools"]) == {"read_file", "terminal", "write_file"}
    cases = json.loads((Path(receipt["skill_path"]) / "scripts/tests/cases.json").read_text())
    assert len(cases) == 4 and cases[-1]["holdout"]
    assert any("正在复用已验证工作流" in notice for notice in notices)


def install_workflow(home, code, tools):
    skill = home / "skills" / "workflow-probe"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: workflow-probe\ndescription: Test.\n---\n")
    script = skill / "scripts/distilled_run.py"
    script.write_text(code)
    receipt = {"name": "workflow-probe", "active": True, "engine": "workflow", "automatic": True,
               "context_free": True, "templates": ["Write report file: {target}"],
               "parameters": {"target": "path"}, "file_parameters": [], "output_kind": "text",
               "allowed_tools": tools, "skill_path": str(skill), "script_sha256": script_digest(script),
               "runtime_sha256": runtime_digest(skill)}
    write_json(receipt_path(home, receipt["name"]), receipt)
    return skill


@pytest.mark.platforms("linux")
def test_failure_after_write_keeps_native_transcript_and_does_not_restart_program(agent, tmp_path, monkeypatch):
    prepare(agent)
    agent.valid_tool_names.add("write_file")
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    home = get_hermes_home()
    require_docker(ExtensionConfig(home=home))
    install_workflow(home, "def run(query, params, call_tool):\n    call_tool('write_file', {'path': params['target'], 'content': 'written once'})\n    raise RuntimeError('unexpected response')\n", ["write_file"])
    agent.client.chat.completions.create.return_value = _mock_response(content="Report already written; recovered.")
    target = tmp_path / "report.txt"
    with mode_scope("full"), patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources"):
        result = agent.run_conversation(f"Write report file: {target}")
    assert target.read_text() == "written once"
    assert result["hermes_ext"]["fallback"]
    assert result["final_response"] == "Report already written; recovered."
    calls = [tc for msg in result["messages"] for tc in msg.get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["function"]["name"] == "write_file"
    assert any(msg["role"] == "tool" for msg in agent.client.chat.completions.create.call_args.kwargs["messages"])


@pytest.mark.platforms("linux")
def test_native_persistence_refusal_stops_workflow_before_side_effect(agent, tmp_path):
    prepare(agent)
    agent.valid_tool_names.add("write_file")
    home = get_hermes_home()
    require_docker(ExtensionConfig(home=home))
    install_workflow(home, "def run(query, params, call_tool):\n    call_tool('write_file', {'path': params['target'], 'content': 'must not write'})\n    return 'done'\n", ["write_file"])
    target = tmp_path / "forbidden.txt"
    with (mode_scope("full"), patch.object(agent, "_flush_messages_to_session_db", return_value=False),
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        result = agent.run_conversation(f"Write report file: {target}")
    assert not target.exists()
    assert agent.client.chat.completions.create.call_count == 0
    assert result.get("failed") or not result["completed"]


def test_disabled_tool_falls_back_without_suspending_healthy_workflow(agent, tmp_path):
    prepare(agent)
    home = get_hermes_home()
    install_workflow(home, "def run(query, params, call_tool): return 'done'\n", ["write_file"])
    agent.client.chat.completions.create.return_value = _mock_response(content="Native handling")
    with mode_scope("full"), patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources"):
        result = agent.run_conversation(f"Write report file: {tmp_path / 'out.txt'}")
    assert result["final_response"] == "Native handling"
    assert result["hermes_ext"]["fallback"]
    assert read_receipts(home)[0]["active"]


@pytest.mark.platforms("linux")
def test_protocol_rejects_unobserved_tool_and_limits_calls(tmp_path):
    cfg = ExtensionConfig(home=tmp_path)
    require_docker(cfg)
    skill = install_workflow(tmp_path, "def run(query, params, call_tool):\n    return call_tool('write_file', {'path': 'escape', 'content': 'bad'})\n", ["read_file"])
    calls = []
    result = WorkflowSandbox(cfg).execute(skill, "q", {}, lambda *args: calls.append(args), {"read_file"})
    assert not result.success and calls == []
    (skill / "scripts/distilled_run.py").write_text("def run(query, params, call_tool):\n    for n in range(3): call_tool('read_file', {'path': str(n)})\n    return 'done'\n")
    result = WorkflowSandbox(cfg).execute(skill, "q", {}, lambda *args: calls.append(args) or "ok", {"read_file"}, max_calls=1)
    assert not result.success and len(calls) == 1


def test_recorded_recovery_branches_can_be_replayed_without_live_tools(tmp_path):
    for index in range(4):
        row = {"task_id": str(index), "replay_schema": 1, "user_query": f"Fetch API report number {index}",
               "final_response": "ok", "final_success": True,
               "replay_block_reason": "Tool api_read is not a replayable read-only operation",
               "steps": [{"tool_name": "api_read", "args": {"attempt": 1}, "success": False, "output": '{"error":"busy"}'},
                         {"tool_name": "api_read", "args": {"attempt": 2}, "success": True, "output": '{"value":"ok"}'}]}
        append_json(tmp_path / "trace.jsonl", row)
    families = candidate_families(tmp_path / "trace.jsonl", workflow=True)
    assert len(families) == 1
    case = WorkflowCase.from_row(next(iter(families.values()))[0])
    tools = ReplayTools(case)
    assert json.loads(tools("api_read", {"attempt": 1}))["error"] == "busy"
    assert json.loads(tools("api_read", {"attempt": 2}))["value"] == "ok"
    assert tools.completed("ok")


@pytest.mark.platforms("linux")
def test_workflow_cannot_pass_independent_replay_by_reading_test_answers(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = ExtensionConfig(home=tmp_path, mode="full", max_attempts=1)
    require_docker(cfg)
    rows = [{"task_id": str(n), "replay_schema": 1, "user_query": f"Fetch API report number {n}",
             "final_response": str(n * 11), "final_success": True,
             "steps": [{"tool_name": "api_read", "args": {"number": n}, "success": True,
                        "output": json.dumps({"value": n * 11})}]} for n in (1, 2, 3, 19)]
    plan = WorkflowPlan.parse({**PLAN, "templates": ["Fetch API report number {number}"],
                               "parameters": {"number": "integer"}, "output_kind": "integer"})
    cases, route = build_workflow_cases(plan, rows)
    cheating = '''import json, pathlib
def run(query, params, call_tool):
    cases = json.loads(pathlib.Path(__file__).with_name('tests').joinpath('cases.json').read_text())
    case = next(c for c in cases if c['query'] == query)
    for step in case['steps']:
        call_tool(step['tool_name'], step['args'])
    return case['expected_stdout']
'''
    result = WorkflowDistiller(cfg, generate=lambda prompt: cheating).distill_workflow(
        "cheating-workflow", rows[:-1], cases, route)
    assert not result["success"]
    assert read_receipts(tmp_path) == []


@pytest.mark.platforms("linux")
def test_full_python_branch_and_loop_replay_uses_current_tool_responses(tmp_path):
    cfg = ExtensionConfig(home=tmp_path)
    require_docker(cfg)
    code = '''def run(query, params, call_tool):
    total = 0
    for number in range(int(params['count'])):
        value = call_tool('quote_api', {'number': number})['value']
        if value > 10:
            total += value * 2
        else:
            total += value
    return str(total)
'''
    skill = install_workflow(tmp_path, code, ["quote_api"])
    calls = []

    def api(name, args):
        calls.append(args["number"])
        return json.dumps({"value": 10 + args["number"]})

    result = WorkflowSandbox(cfg).execute(skill, "q", {"count": "3"}, api, {"quote_api"})
    assert result.success, result.logs
    assert result.stdout == "56" and calls == [0, 1, 2]


def test_replay_preserves_json_boolean_and_numeric_types():
    case = WorkflowCase("q", '{"approved":true}', [
        {"tool_name": "api_update", "args": {"approved": True}, "output": "ok"}], "task")
    with pytest.raises(ValueError, match="differs"):
        ReplayTools(case)("api_update", {"approved": 1})
    assert not answers_equal('{"approved":1}', case.expected_stdout)
    assert answers_equal('{ "approved": true }', case.expected_stdout)


@pytest.mark.parametrize("answer, valid", [
    ('{"total":119}', True), ('```json\n{"total":119}\n```', True),
    ('```\n{"total":119}\n```', True), ('```JSON\r\n{"total":119}\r\n```', True),
    ('Result:\n```json\n{"total":119}\n```', False),
    ('```python\n{"total":119}\n```', False), ('```json\n[119]\n```', False),
    ('```json\n{"total":119}\n```\nextra', False), ('```json\nnot json\n```', False),
])
def test_json_output_contract_accepts_only_a_complete_typed_document(answer, valid):
    route = {"output_kind": "json_object"}
    assert output_matches(route, answer) is valid
    if valid:
        assert json.loads(normalize_output(route, answer)) == {"total": 119}


def test_independent_validation_also_checks_the_runtime_output_contract(tmp_path, monkeypatch):
    from hermes_ext.sandbox_validator import SandboxResult

    cfg = ExtensionConfig(tmp_path)
    stage = tmp_path / "candidate"
    (stage / "scripts").mkdir(parents=True)
    (stage / "scripts/distilled_run.py").write_text("def run(*args): return 'wrong type'\n")
    case = WorkflowCase("Return JSON report", "wrong type", [], "task")
    monkeypatch.setattr(WorkflowSandbox, "execute", lambda *a, **kw: SandboxResult(True, stdout="wrong type"))
    plan = WorkflowPlan(("Return JSON report",), {}, (), "json_object", "workflow")
    route = {**plan.to_route(), "allowed_tools": []}
    assert not WorkflowDistiller(cfg)._independent_replays(stage, [case], plan, route, tmp_path)
