"""Contracts for profile isolation, staging, mining and verified execution."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_ext.admission import repair_budget
from hermes_ext.config import ExtensionConfig, mode_scope
from hermes_ext.distiller import SkillDistiller
from hermes_ext.executor import DistilledSkillExecutor
from hermes_ext.miner import find_distillation_candidates
from hermes_ext.registry import receipt_path
from hermes_ext.replay import ReplayCase, template_pattern
from hermes_ext.sandbox_validator import SandboxResult
from hermes_ext.storage import append_json, copy_skill
from hermes_ext.tracer import observe_tool, trace_turn

SKILL = "---\nname: probe\ndescription: Use for extension admission tests.\n---\n# Probe\n"


class ContractValidator:
    def __init__(self, cfg=None):
        self.snapshots = []

    def validate(self, directory):
        self.snapshots.append(directory)
        script = directory / "scripts" / "run.py"
        if script.exists() and "BAD" in script.read_text():
            return SandboxResult(False, stderr="assertion failed")
        return SandboxResult(True)

    def replay(self, directory, query, *, data_dir=None):
        return SandboxResult(True, stdout=query.rsplit(" ", 1)[-1])


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    return ExtensionConfig(home=tmp_path, mode="full", trace=True)


def test_native_batch_is_invisible_until_validated_and_rolls_back(profile, monkeypatch):
    from tools import skill_manager_tool as smt
    from hermes_ext import admission
    live = profile.home / "skills" / "probe"
    live.mkdir(parents=True)
    (live / "SKILL.md").write_text(SKILL)
    validator = ContractValidator()

    def validate(stage):
        assert stage != live
        assert not (live / "scripts" / "run.py").exists()
        assert (stage / "references" / "note.md").read_text() == "new"
        return ContractValidator.validate(validator, stage)

    validator.validate = validate
    monkeypatch.setattr(admission, "load_settings", lambda: profile)
    monkeypatch.setattr(admission, "SandboxValidator", lambda cfg: validator)
    ops = [{"action": "write_file", "name": "probe", "file_path": "references/note.md", "file_content": "new"},
           {"action": "write_file", "name": "probe", "file_path": "scripts/run.py", "file_content": "BAD"}]
    rejected = json.loads(smt.skill_manage("", "", operations=ops))
    assert rejected["sandbox_rejected"] is True
    assert (live / "SKILL.md").read_text() == SKILL
    assert not (live / "references").exists()
    ops[1]["file_content"] = "print('ok')"
    accepted = json.loads(smt.skill_manage("", "", operations=ops))
    assert accepted["success"] is True
    assert accepted["sandbox_validated"] is True
    assert (live / "scripts" / "run.py").read_text() == "print('ok')"


def test_single_create_rejection_preserves_absence_and_limits_repair(profile, monkeypatch):
    from tools import skill_manager_tool as smt
    from hermes_ext import admission
    validator = ContractValidator()
    validator.validate = lambda path: SandboxResult(False, stderr="test failed")
    monkeypatch.setattr(admission, "load_settings", lambda: profile)
    monkeypatch.setattr(admission, "SandboxValidator", lambda cfg: validator)
    with repair_budget():
        results = [json.loads(smt.skill_manage("create", "probe", content=SKILL)) for _ in range(4)]
    assert all(not row["success"] for row in results)
    assert results[-1]["retryable"] is False
    assert not (profile.home / "skills" / "probe").exists()


def test_mining_requires_consecutive_success_and_ignores_torn_rows(tmp_path):
    path = tmp_path / "traces.jsonl"
    steps = [{"tool_name": "read_file", "success": True}, {"tool_name": "terminal", "success": True}]
    for i, ok in enumerate([True, True, False, True, True]):
        append_json(path, {"task_id": str(i), "steps": steps, "final_success": ok})
    assert find_distillation_candidates(path) == {}
    with path.open("a") as out:
        out.write('{bad row\n')
    append_json(path, {"task_id": "last", "steps": steps, "final_success": True})
    candidates = find_distillation_candidates(path)
    assert [row["task_id"] for row in candidates["read_file -> terminal"]] == ["3", "4", "last"]


def test_trace_uses_turn_delta_redaction_and_failed_exit(profile, monkeypatch):
    from hermes_ext import tracer
    monkeypatch.setattr(tracer, "load_settings", lambda: profile)
    agent = SimpleNamespace(session_total_tokens=100)
    with trace_turn(agent, "hello", "one") as trace:
        observe_tool(agent, "read_file", {"api_key": "do-not-store"}, "ok", success=True,
                     latency_s=0.25, call_id="a")
        agent.session_total_tokens = 107
        trace.result = {"completed": True, "final_response": "done"}
    with pytest.raises(RuntimeError), trace_turn(agent, "second", "two"):
        raise RuntimeError("simulated provider error")
    rows = [json.loads(line) for line in profile.trace_path.read_text().splitlines()]
    assert rows[0]["total_tokens"] == 7
    assert rows[0]["steps"][0]["args"]["api_key"] == "<redacted>"
    assert rows[0]["steps"][0]["latency_ms"] == 250
    assert rows[1]["final_success"] is False
    assert "do-not-store" not in profile.trace_path.read_text()
    assert agent._hermes_ext_trace is None


def examples():
    rows = [{"task_id": str(n), "user_query": f"Return the integer: {n}", "final_response": str(n),
             "final_success": True, "steps": [{"tool_name": "a", "success": True},
                                               {"tool_name": "b", "success": True}]}
            for n in (1, 2, 3)]
    cases = [ReplayCase(f"Return the integer: {n}", str(n)) for n in (1, 2, 3, 5)]
    return rows, cases


def test_distillation_publishes_only_after_replays_and_suspends_changed_code(profile):
    rows, cases = examples()
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "print('placeholder for injected sandbox transport')\n"

    validator = ContractValidator()
    result = SkillDistiller(profile, generate, validator).distill(
        "echo-number", rows, cases, "Return the integer: {value}")
    assert result["success"] is True
    assert "Return the integer: 5" not in prompts[0]
    receipt = json.loads(receipt_path(profile.home, "echo-number").read_text())
    assert receipt["replay_count"] == 4
    executor = DistilledSkillExecutor(profile, validator)
    assert executor.try_execute("Return the integer: 7")["output"] == "7"
    script = Path(receipt["skill_path"]) / "scripts" / "distilled_run.py"
    script.write_text("raise RuntimeError('changed')")
    calls = []
    result = executor.execute("Return the integer: 8", lambda q: calls.append(q) or {"answer": "8"})
    assert result["fallback"] is True
    assert calls == ["Return the integer: 8"]
    assert json.loads(receipt_path(profile.home, "echo-number").read_text())["active"] is False
    assert executor.try_execute("Return the integer: 9")["mode"] == "native_llm"


def test_distillation_rejects_missing_holdout_and_failed_equivalence(profile):
    rows, cases = examples()
    distiller = SkillDistiller(profile, lambda prompt: "print(0)", ContractValidator())
    with pytest.raises(ValueError, match="holdout"):
        distiller.distill("probe", rows, cases[:3], "Return the integer: {value}")
    validator = ContractValidator()
    validator.replay = lambda *a, **k: SandboxResult(True, stdout="wrong")
    result = SkillDistiller(profile, lambda p: "print(0)", validator).distill(
        "probe", rows, cases, "Return the integer: {value}")
    assert result["success"] is False
    assert result["attempts"] == 3
    assert not receipt_path(profile.home, "probe").exists()


def test_ablation_oracles_are_independent_of_agent_success(tmp_path):
    from eval.run_ablation import run_benchmark
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"id": "one", "query": "one", "expected_stdout": "correct"}) + "\n")
    report = run_benchmark("baseline", path, lambda q, mode: {
        "completed": True, "output": "wrong", "tokens": 12, "fallback": False})
    assert report["success_rate"] == 0
    assert report["avg_tokens"] == 12


def test_template_and_fixture_paths_do_not_allow_arbitrary_routes_or_escape():
    with pytest.raises(ValueError):
        template_pattern("{anything}")
    with pytest.raises(ValueError):
        ReplayCase.parse({"query": "q", "expected_stdout": "r", "files": {"../escape": "bad"}})
    assert not template_pattern("Return the integer: {value}").fullmatch("Other operation: 123")


def test_runtime_bundle_tracks_helpers_and_excludes_answers_and_bytecode(tmp_path):
    from hermes_ext.registry import runtime_digest
    from hermes_ext.storage import copy_runtime_skill
    source = tmp_path / "source"
    (source / "scripts" / "tests").mkdir(parents=True)
    (source / "scripts" / "tests" / "cases.json").write_text("trusted answers")
    (source / "assets" / "tests").mkdir(parents=True)
    helper = source / "assets" / "tests" / "helper.py"
    helper.write_text("value = 1")
    (source / "stale.pyc").write_bytes(b"stale bytecode")
    digest = runtime_digest(source)
    target = tmp_path / "runtime"
    copy_runtime_skill(source, target)
    assert runtime_digest(target) == digest
    assert not (target / "scripts" / "tests").exists()
    assert not (target / "stale.pyc").exists()
    helper.write_text("value = 2")
    assert runtime_digest(source) != digest


def test_receipt_write_failure_restores_previous_skill(profile, monkeypatch):
    from hermes_ext import distiller as module
    target = profile.home / "skills" / "probe"
    target.mkdir(parents=True)
    (target / "SKILL.md").write_text("original")
    root = profile.home / "staging"
    stage = root / "probe"
    (stage / "scripts").mkdir(parents=True)
    (stage / "SKILL.md").write_text("candidate")
    (stage / "scripts" / "distilled_run.py").write_text("print('candidate')")

    def fail_write(*args, **kwargs):
        raise OSError("simulated registry disk error")

    monkeypatch.setattr(module, "write_json", fail_write)
    with pytest.raises(OSError, match="registry disk"):
        SkillDistiller(profile)._publish(root, stage, target, "probe", "Some specific template", [], [], 1)
    assert (target / "SKILL.md").read_text() == "original"
    assert (stage / "SKILL.md").read_text() == "candidate"


def test_mode_override_is_nested_and_profile_scoped(profile):
    from hermes_ext.config import load_settings
    with mode_scope("full"):
        assert load_settings().home == profile.home
        assert load_settings().mode == "full"
        with mode_scope("baseline"):
            assert load_settings().mode == "baseline"
        assert load_settings().mode == "full"


def test_registered_pipeline_does_not_retry_same_failed_examples(profile, monkeypatch):
    from dataclasses import asdict
    from hermes_ext import pipeline
    rows, cases = examples()
    for row in rows:
        append_json(profile.trace_path, row)
    pipeline.register_job(profile, "probe", "Return the integer: {value}", "a -> b",
                          [asdict(case) for case in cases])
    calls = []

    class RejectingDistiller:
        def __init__(self, cfg):
            pass

        def distill(self, *args):
            calls.append(args)
            return {"success": False, "error": "bad code"}

    monkeypatch.setattr(pipeline, "SkillDistiller", RejectingDistiller)
    assert pipeline.run_pipeline(profile)["success"] is False
    assert pipeline.run_pipeline(profile)["jobs"][0]["skipped"]
    assert len(calls) == 1


@pytest.mark.platforms("posix")
def test_staging_rejects_symlink_inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "escape").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="redirect"):
        copy_skill(source, tmp_path / "copy")
