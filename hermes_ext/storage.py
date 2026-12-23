"""Private, profile-local JSON state and bounded skill copies."""

import json
import os
import shutil
from pathlib import Path
from typing import Any

from tools.skill_usage import skill_file_lock
from utils import atomic_write_text


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2), create_mode=0o600)


def append_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with skill_file_lock(path.with_suffix(path.suffix + ".lock")):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def copy_skill(source: Path, target: Path) -> None:
    """Reject redirects/special files before copying anything into a sandbox mount."""
    if source.is_symlink():
        raise ValueError(f"Sandbox admission does not accept symlinked skills: {source.name}")
    size = 0
    files = list(source.rglob("*")) if source.exists() else []
    if len(files) > 2000:
        raise ValueError("Skill exceeds the 2000-entry sandbox limit")
    for path in files:
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Skill contains a redirect or special file: {path.name}")
        if path.is_file():
            size += path.stat().st_size
    if size > 32 * 1024 * 1024:
        raise ValueError("Skill exceeds the 32 MiB sandbox limit")
    if source.exists():
        shutil.copytree(source, target)
    else:
        target.mkdir(parents=True)
    # The non-root container must be able to traverse/read its private bind mount.
    for path in [target, *target.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)


def copy_runtime_skill(source: Path, target: Path) -> None:
    """Runtime and independent replays cannot read the trusted test answers."""
    copy_skill(source, target)
    for tests in (target / "tests", target / "scripts" / "tests"):
        if tests.exists():
            shutil.rmtree(tests)
    for cache in list(target.rglob("__pycache__")):
        if cache.is_dir():
            shutil.rmtree(cache)
    for path in target.rglob("*"):
        if path.is_file() and path.suffix in {".pyc", ".pyo"}:
            path.unlink()
