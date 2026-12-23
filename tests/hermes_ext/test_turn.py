"""Extension hooks through the actual AIAgent turn/finalization pipeline."""

import json
from unittest.mock import patch

from hermes_constants import get_hermes_home
from hermes_ext.config import mode_scope
from hermes_ext.registry import receipt_path, runtime_digest, script_digest
from hermes_ext.sandbox_validator import SandboxResult
from hermes_ext.storage import write_json
from tests.agent import test_run_agent as base
from tests.agent.test_run_agent import _mock_response, _mock_tool_call

agent = base.agent
_mock_plugin_discovery = base._mock_plugin_discovery


def prepare(agent):
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False


def install_receipt():
    home = get_hermes_home()
    skill = home / "skills" / "ext-number"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: ext-number\ndescription: Test.\n---\n# Number\n")
    script = skill / "scripts" / "distilled_run.py"
    script.write_text("print(42)\n")
    write_json(receipt_path(home, "ext-number"), {
        "name": "ext-number", "active": True, "skill_path": str(skill),
        "template": "Double the integer: {number}", "script_sha256": script_digest(script),
        "runtime_sha256": runtime_digest(skill),
    })
    return home


def test_fast_path_uses_native_finalizer_without_model_call(agent):
    prepare(agent)
    home = install_receipt()
    with (mode_scope("full"),
          patch("hermes_ext.sandbox_validator.SandboxValidator.replay", return_value=SandboxResult(True, "42\n")),
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        result = agent.run_conversation("Double the integer: 21")
    assert result["completed"] is True
    assert result["final_response"] == "42"
    assert result["hermes_ext"]["mode"] == "distilled"
    assert result["hermes_ext"]["tokens"] == 0
    assert agent.client.chat.completions.create.call_count == 0
    assert result["messages"][-1]["role"] == "assistant"
    assert result["messages"][-1]["content"] == "42"
    trace = json.loads((home / "traces" / "trajectories.jsonl").read_text().splitlines()[-1])
    assert trace["final_success"] is True


def test_runtime_failure_continues_same_native_turn_and_records_tools(agent):
    prepare(agent)
    home = install_receipt()
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content=None, tool_calls=[_mock_tool_call("web_search", '{"query":"x"}')]),
        _mock_response(content="native recovery"),
    ]
    with (mode_scope("full"),
          patch("hermes_ext.sandbox_validator.SandboxValidator.replay", return_value=SandboxResult(False, stderr="broken")),
          patch("tools.calls.handle_function_call", return_value='{"success":true,"data":"example"}'),
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        result = agent.run_conversation("Double the integer: broken")
    assert result["completed"] is True
    assert result["final_response"] == "native recovery"
    assert result["hermes_ext"]["fallback"] is True
    assert agent.client.chat.completions.create.call_count == 2
    trace = json.loads((home / "traces" / "trajectories.jsonl").read_text().splitlines()[-1])
    assert [s["tool_name"] for s in trace["steps"]] == ["web_search"]
    assert json.loads(receipt_path(home, "ext-number").read_text())["needs_redistillation"] is True


def test_existing_history_stays_on_native_loop(agent):
    prepare(agent)
    install_receipt()
    agent.client.chat.completions.create.return_value = _mock_response(content="native follow-up")
    history = [{"role": "user", "content": "Earlier question"}, {"role": "assistant", "content": "Earlier answer"}]
    with (mode_scope("full"), patch("hermes_ext.sandbox_validator.SandboxValidator.replay") as replay,
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        result = agent.run_conversation("Double the integer: 21", conversation_history=history)
    replay.assert_not_called()
    assert result["final_response"] == "native follow-up"
