"""Profile-bound settings, with a context-local ablation override."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Literal

from hermes_cli.config import read_raw_config_readonly
from hermes_constants import get_hermes_home

Mode = Literal["baseline", "sandbox_only", "full"]
_MODE: ContextVar[Mode | None] = ContextVar("hermes_ext_mode", default=None)


@dataclass(frozen=True)
class ExtensionConfig:
    home: Path
    mode: Mode = "baseline"
    trace: bool = False
    auto_distill: bool = False
    auto_discover: bool = True
    workflow_distill: bool = True
    learning_retry_seconds: float = 3600.0
    learning_jobs_per_run: int = 1
    sandbox_image: str = "hermes-sandbox:latest"
    timeout: float = 30.0
    min_hits: int = 3
    max_attempts: int = 3
    require_tests: bool = True
    max_trace_chars: int = 32000
    workspace: Path | None = None

    @property
    def trace_path(self) -> Path:
        return self.home / "traces" / "trajectories.jsonl"


def load_settings() -> ExtensionConfig:
    raw = read_raw_config_readonly().get("hermes_ext", {}) or {}
    if not isinstance(raw, dict):
        raise ValueError("hermes_ext must be a configuration mapping")
    mode = raw.get("mode", "baseline")
    if mode not in ("baseline", "sandbox_only", "full"):
        raise ValueError("hermes_ext.mode must be baseline, sandbox_only, or full")
    timeout = float(raw.get("timeout", 30))
    min_hits = int(raw.get("min_hits", 3))
    attempts = int(raw.get("max_attempts", 3))
    chars = int(raw.get("max_trace_chars", 32000))
    retry = float(raw.get("learning_retry_seconds", 3600))
    jobs = int(raw.get("learning_jobs_per_run", 1))
    if not 1 <= timeout <= 300 or min_hits < 3 or not 1 <= attempts <= 3 or chars < 1024:
        raise ValueError("Invalid hermes_ext timeout/min_hits/max_attempts/max_trace_chars")
    if retry < 60 or not 1 <= jobs <= 5:
        raise ValueError("Invalid automatic-learning retry interval or job limit")
    for key in ("trace", "require_tests", "auto_distill", "auto_discover", "workflow_distill"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"hermes_ext.{key} must be boolean")
    cfg = ExtensionConfig(
        home=get_hermes_home(), mode=mode, trace=raw.get("trace", mode != "baseline"),
        auto_distill=raw.get("auto_distill", mode == "full"),
        auto_discover=raw.get("auto_discover", True), learning_retry_seconds=retry,
        workflow_distill=raw.get("workflow_distill", True),
        learning_jobs_per_run=jobs,
        sandbox_image=str(raw.get("sandbox_image", "hermes-sandbox:latest")),
        timeout=timeout, min_hits=min_hits, max_attempts=attempts,
        require_tests=raw.get("require_tests", True), max_trace_chars=chars,
        workspace=Path(raw["workspace"]).expanduser().resolve() if raw.get("workspace") else None,
    )
    override = _MODE.get()
    return replace(cfg, mode=override, trace=True, auto_distill=False) if override else cfg


@contextmanager
def mode_scope(mode: Mode) -> Iterator[None]:
    if mode not in ("baseline", "sandbox_only", "full"):
        raise ValueError(f"Unknown ablation mode: {mode}")
    token = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(token)
