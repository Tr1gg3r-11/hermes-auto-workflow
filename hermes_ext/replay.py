"""Trusted replay cases and conservative literal-template routing."""

import json
import re
import string
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class ReplayCase:
    query: str
    expected_stdout: str
    files: dict[str, str] = field(default_factory=dict)
    holdout: bool = False
    source_task_id: str = ""

    @classmethod
    def parse(cls, raw: dict) -> "ReplayCase":
        if not isinstance(raw.get("query"), str) or not isinstance(raw.get("expected_stdout"), str):
            raise ValueError("Replay cases require string query and expected_stdout")
        files = raw.get("files", {})
        if not isinstance(files, dict) or len(files) > 100:
            raise ValueError("Replay files must be a mapping of at most 100 text files")
        for name, content in files.items():
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or not path.parts or "\\" in name
                    or ":" in name or not isinstance(content, str)):
                raise ValueError("Replay files must be relative text paths without traversal")
        if len(json.dumps(raw)) > 1024 * 1024:
            raise ValueError("Replay case exceeds 1 MiB")
        if not isinstance(raw.get("holdout", False), bool) or not isinstance(raw.get("source_task_id", ""), str):
            raise ValueError("Invalid replay provenance")
        return cls(raw["query"], raw["expected_stdout"], dict(files), raw.get("holdout", False), raw.get("source_task_id", ""))

    def materialize(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True, mode=0o755)
        root.chmod(0o755)
        for name, content in self.files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            path.chmod(0o644)


def template_pattern(template: str) -> re.Pattern:
    """Only literal strings and named non-empty single-line slots; no raw regex."""
    parts, fields, literal_chars = [], set(), 0
    for literal, name, spec, conversion in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        literal_chars += len(literal.strip())
        if name is not None:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or spec or conversion or name in fields:
                raise ValueError("Route template needs unique plain named fields")
            fields.add(name)
            parts.append(fr"(?P<{name}>[^\r\n]+?)")
    if literal_chars < 6 or len(fields) > 8:
        raise ValueError("Route template needs at least 6 literal characters and at most 8 slots")
    return re.compile("".join(parts))


REPLAY_TEST = '''"""Replay contract generated from captured or operator-supplied cases."""
import json
import pathlib
import subprocess
import sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = json.loads(pathlib.Path(__file__).with_name("cases.json").read_text())

@pytest.mark.parametrize("case", CASES)
def test_historical_equivalence(case, tmp_path):
    for name, content in case.get("files", {}).items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "distilled_run.py"),
         "--query", case["query"], "--data-dir", str(tmp_path)],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == case["expected_stdout"].strip()
'''
