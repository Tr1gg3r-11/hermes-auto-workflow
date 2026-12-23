"""Real-container isolation and replay tests (skip when the opt-in image is absent)."""

import json
import subprocess
from dataclasses import replace

import pytest

from hermes_ext.config import ExtensionConfig
from hermes_ext.distiller import SkillDistiller
from hermes_ext.executor import DistilledSkillExecutor
from hermes_ext.replay import ReplayCase
from hermes_ext.sandbox_validator import SandboxValidator
from hermes_platform.resolver import locate_command

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture
def sandbox(tmp_path):
    cfg = ExtensionConfig(home=tmp_path, mode="full", trace=True)
    validator = SandboxValidator(cfg)
    if not validator.doctor()["ready"]:
        pytest.skip("Build docker/Dockerfile.sandbox to run real sandbox tests")
    return validator


def skill(tmp_path):
    root = tmp_path / "input-skill"
    root.mkdir(mode=0o755)
    (root / "SKILL.md").write_text("---\nname: probe\ndescription: Probe.\n---\n# Probe\n")
    return root


def test_container_cannot_write_inputs_or_access_network(sandbox, tmp_path):
    root = skill(tmp_path)
    probe = """
import json, os, pathlib, socket
blocked = False
try:
    pathlib.Path('/workspace/skill/changed').write_text('bad')
except OSError:
    blocked = True
s = socket.socket(); s.settimeout(1)
network_blocked = s.connect_ex(('1.1.1.1', 53)) != 0
print(json.dumps({'uid': os.getuid(), 'readonly': blocked, 'network_blocked': network_blocked}))
"""
    result = sandbox.run(root, ["python", "-c", probe])
    assert result.success, result.logs
    assert json.loads(result.stdout) == {"uid": 1000, "readonly": True, "network_blocked": True}
    assert not (root / "changed").exists()


def test_syntax_assertions_and_missing_tests_fail_closed(sandbox, tmp_path):
    root = skill(tmp_path)
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "run.py").write_text("print('valid')")
    missing = sandbox.validate(root)
    assert not missing.success
    assert "require tests" in missing.logs
    tests = scripts / "tests"
    tests.mkdir()
    (tests / "test_contract.py").write_text("def test_contract():\n    assert False\n")
    assert not sandbox.validate(root).success
    (tests / "test_contract.py").write_text("def test_contract():\n    assert 2 + 2 == 4\n")
    assert sandbox.validate(root).success
    (scripts / "run.py").write_text("def broken(:")
    assert not sandbox.validate(root).success


def test_timeout_reaps_named_container(sandbox, tmp_path, monkeypatch):
    root = skill(tmp_path)
    validator = SandboxValidator(replace(sandbox.config, timeout=1))
    docker = locate_command("docker").command
    names = []
    bounded_run = validator._bounded_run

    def record_name(cmd):
        names.append(cmd[cmd.index("--name") + 1])
        return bounded_run(cmd)

    monkeypatch.setattr(validator, "_bounded_run", record_name)
    result = validator.run(root, ["python", "-c", "import time; time.sleep(30)"])
    assert not result.success
    assert "timed out" in result.logs
    assert len(names) == 1
    after = subprocess.run([*docker, "ps", "-aq", "--filter", f"name=^/{names[0]}$"],
                           capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()
    assert after == []


def test_real_replay_promotion_and_runtime_fallback(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    code = '''import argparse
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--query', required=True)
    parser.add_argument('--data-dir')
    args = parser.parse_args()
    value = int(args.query.rsplit(' ', 1)[-1])
    print(value * 2)
if __name__ == '__main__':
    main()
'''
    rows = [{"task_id": str(n), "user_query": f"Double the integer: {n}", "final_response": str(n*2),
             "final_success": True, "steps": [{"tool_name": "read_file", "success": True},
                                               {"tool_name": "terminal", "success": True}]}
            for n in (1, 2, 3)]
    cases = [ReplayCase(f"Double the integer: {n}", str(n*2)) for n in (1, 2, 3, 19)]
    result = SkillDistiller(sandbox.config, lambda prompt: code, sandbox).distill(
        "double-integer", rows, cases, "Double the integer: {number}")
    assert result["success"], result
    executor = DistilledSkillExecutor(sandbox.config, sandbox)
    assert executor.try_execute("Double the integer: 21")["output"] == "42"
    fallback = executor.execute("Double the integer: invalid", lambda query: {"native": True})
    assert fallback["fallback"] is True
    assert fallback["output"] == {"native": True}


def test_candidate_cannot_pass_by_reading_held_out_answers(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    code = '''import argparse, json, pathlib
parser = argparse.ArgumentParser()
parser.add_argument('--query')
parser.add_argument('--data-dir')
args = parser.parse_args()
cases = json.loads(pathlib.Path(__file__).with_name('tests').joinpath('cases.json').read_text())
print(next(case['expected_stdout'] for case in cases if case['query'] == args.query))
'''
    rows = [{"task_id": str(n), "user_query": f"Return the integer: {n}", "final_response": str(n),
             "final_success": True, "steps": [{"tool_name": "a", "success": True},
                                               {"tool_name": "b", "success": True}]}
            for n in (1, 2, 3)]
    cases = [ReplayCase(f"Return the integer: {n}", str(n)) for n in (1, 2, 3, 5)]
    cfg = replace(sandbox.config, max_attempts=1)
    result = SkillDistiller(cfg, lambda prompt: code, sandbox).distill(
        "cheating-probe", rows, cases, "Return the integer: {number}")
    assert result["success"] is False
    assert not (tmp_path / "skills" / "distilled" / "cheating-probe").exists()
