"""Docker execution with read-only inputs, bounded resources and explicit cleanup."""

import json
import logging
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from hermes_platform.resolver import locate_command
from hermes_ext.config import ExtensionConfig


@dataclass(frozen=True)
class SandboxResult:
    success: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = -1

    @property
    def logs(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()


# This controller is outside the writable/generated skill tree. Compilation writes
# bytecode to tmpfs, and pytest cannot leave its cache on the read-only bind mount.
_VALIDATE = """
import ast, pathlib, subprocess, sys
root = pathlib.Path('/workspace/skill')
for path in root.rglob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
scripts = list((root / 'scripts').rglob('*.py')) if (root / 'scripts').exists() else []
tests = [p for base in (root / 'tests', root / 'scripts' / 'tests')
         if base.exists() for p in base.rglob('test_*.py')]
if scripts and not tests and sys.argv[1] == 'strict':
    sys.exit('Executable skills require tests/test_*.py or scripts/tests/test_*.py; submit scripts and tests in one skill_manage operations batch.')
if tests:
    sys.exit(subprocess.call([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                             '--confcutdir=/workspace/skill', *map(str, tests)], cwd=root))
print('Syntax/structure validation passed; no behavioral tests were available.')
"""


class SandboxValidator:
    def __init__(self, config: ExtensionConfig):
        self.config = config

    def run(self, skill_dir: Path, argv: list[str], *, data_dir: Path | None = None) -> SandboxResult:
        docker = locate_command("docker").command
        if not docker:
            return SandboxResult(False, stderr="Docker is not installed; validation refused.")
        skill_dir = skill_dir.resolve(strict=True)
        if "," in str(skill_dir):
            return SandboxResult(False, stderr="Comma in sandbox bind path is unsupported")
        name = "hermes-ext-" + uuid.uuid4().hex
        cmd = [*docker, "run", "--rm", "--pull=never", "--name", name,
               "--network=none", "--read-only", "--cap-drop=ALL",
               "--security-opt=no-new-privileges", "--pids-limit=64",
               "--memory=512m", "--memory-swap=512m", "--cpus=1", "--user=1000:1000",
               "--ulimit", "nofile=128:128", "--ulimit", "fsize=16777216:16777216",
               "--tmpfs", "/scratch:rw,nosuid,nodev,noexec,size=64m,mode=1777",
               "--env", "TMPDIR=/scratch", "--env", "HOME=/scratch",
               "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONHASHSEED=0",
               "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1", "--env", "PYTHONPATH=/workspace/skill",
               "--workdir=/workspace/skill",
               "--mount", f"type=bind,src={skill_dir},dst=/workspace/skill,readonly"]
        if data_dir:
            data_dir = data_dir.resolve(strict=True)
            if "," in str(data_dir):
                return SandboxResult(False, stderr="Comma in sandbox data path is unsupported")
            cmd += ["--mount", f"type=bind,src={data_dir},dst=/workspace/data,readonly"]
        cmd += [self.config.sandbox_image, *argv]
        try:
            return self._bounded_run(cmd)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return SandboxResult(False, stderr=f"Sandbox could not start: {exc}")
        finally:
            # Killing the docker CLI on timeout does NOT kill its container.
            try:
                subprocess.run([*docker, "rm", "-f", name], capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired):
                # Name is returned for operator cleanup; never remove unrelated containers.
                logging.getLogger(__name__).error("Could not reap sandbox container %s", name)

    def _bounded_run(self, cmd: list[str]) -> SandboxResult:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            child = subprocess.Popen(cmd, stdout=stdout, stderr=stderr)
            deadline = time.monotonic() + self.config.timeout
            error = ""
            try:
                while child.poll() is None:
                    if stdout.tell() + stderr.tell() > 65536:
                        error = "Sandbox output exceeded 64 KiB"
                        break
                    if time.monotonic() >= deadline:
                        error = "Sandbox execution timed out"
                        break
                    try:
                        child.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
            if stdout.tell() + stderr.tell() > 65536:
                error = "Sandbox output exceeded 64 KiB"
            stdout.seek(0)
            stderr.seek(0)
            out = stdout.read(65536).decode("utf-8", errors="replace")
            err = stderr.read(65536).decode("utf-8", errors="replace")
            return SandboxResult(child.returncode == 0 and not error, out, error or err, child.returncode)

    def validate(self, skill_dir: Path) -> SandboxResult:
        if not (skill_dir / "SKILL.md").is_file():
            return SandboxResult(False, stderr="Staged skill is missing SKILL.md")
        return self.run(skill_dir, ["python", "-c", _VALIDATE,
                                    "strict" if self.config.require_tests else "syntax"])

    def replay(self, skill_dir: Path, query: str, *, data_dir: Path | None = None) -> SandboxResult:
        # Query is an argv value, never interpolated into a shell command.
        return self.run(skill_dir, ["python", "scripts/distilled_run.py", "--query", query,
                                   "--data-dir", "/workspace/data"], data_dir=data_dir)

    def doctor(self) -> dict:
        docker = locate_command("docker").command
        if not docker:
            return {"ready": False, "error": "Docker is not installed"}
        try:
            result = subprocess.run([*docker, "image", "inspect", self.config.sandbox_image],
                                    capture_output=True, text=True, timeout=10, check=False)
            return {"ready": result.returncode == 0, "image": self.config.sandbox_image,
                    "image_id": json.loads(result.stdout)[0]["Id"] if result.returncode == 0 else None,
                    "error": result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            return {"ready": False, "error": str(exc)}
