"""Collect bounded replay inputs only after a native tool succeeds."""

import ast
import json
import re
import shlex
from pathlib import Path

from hermes_ext.redaction import redact
from hermes_ext.learning.python_cells import replayable_cell
from terminal_backends.workspace_paths import _resolve_path_for_task, _terminal_env_type_for_task, container_backend_for_task

_CONTEXT = re.compile(r"上面|上述|刚才|上一个|之前那个|同上|它的|这份|那份|这段|再来一次|"
                      r"\b(previous|above|earlier|that file|same as|it|those)\b", re.IGNORECASE)
_WRITES = frozenset(("write", "write_text", "write_bytes", "unlink", "remove", "rmdir", "mkdir",
                    "rename", "replace", "system", "popen", "run", "call", "Popen", "connect",
                    "request", "urlopen", "to_csv", "to_json", "to_excel", "dump", "dumps_file"))
_DYNAMIC = frozenset(("exec", "eval", "compile", "__import__", "getattr", "setattr"))
_EXTERNAL_STATE = frozenset(("requests", "httpx", "urllib", "socket", "subprocess", "openai",
                             "os", "time", "datetime", "random", "secrets", "uuid"))


def context_dependent(query: str) -> bool:
    return bool(_CONTEXT.search(query))


def local_inputs_available(task_id: str) -> bool:
    return _terminal_env_type_for_task(task_id) == "local" and container_backend_for_task(task_id) is None


def _python_source(command: str) -> str | None:
    heredoc = re.fullmatch(r"\s*python(?:3(?:\.\d+)?)?\s+-\s*<<\s*['\"]?(\w+)['\"]?\s*\n(.*)\n\1\s*",
                          command, re.DOTALL)
    if heredoc:
        return heredoc[2]
    words = shlex.split(command)
    if len(words) == 3 and re.fullmatch(r"python(?:3(?:\.\d+)?)?", words[0]) and words[1] == "-c":
        return words[2]
    return None


def _read_only_python(source: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            if _EXTERNAL_STATE.intersection(names):
                return False
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        if name in _DYNAMIC or name in _WRITES:
            return False
        if name == "open":
            mode = next((k.value for k in node.keywords if k.arg == "mode"),
                        node.args[1] if len(node.args) > 1 else ast.Constant("r"))
            if not isinstance(mode, ast.Constant) or mode.value not in ("r", "rt", "rb"):
                return False
    return True


def read_only_command(command: str) -> bool:
    """Conservative eligibility gate; unfamiliar commands keep native execution."""
    try:
        if "$(" in command or "`" in command:
            return False
        source = _python_source(command)
        if source is not None:
            return _read_only_python(source)
        words = shlex.split(command)
        if not words or re.search(r"[<>|;&\n]", command):
            return False
        return words[0] in {"cat", "wc", "head", "tail", "sort", "uniq", "cut", "grep", "rg", "jq"}
    except (ValueError, SyntaxError):
        return False


def snapshot_text(path: Path, max_bytes: int = 262144) -> str:
    path = path.resolve(strict=True)
    denied = {".ssh", ".aws", "credentials", "auth.json", "secrets.json"}
    if any(part.lower() in denied or part.lower().startswith(".env") for part in path.parts):
        raise ValueError("Credential files are not replay inputs")
    if not path.is_file() or path.stat().st_size > max_bytes or path.suffix.lower() in {".pem", ".key"}:
        raise ValueError("Replay inputs must be bounded regular text files")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes or b"\0" in data:
        raise ValueError("Replay input is too large or binary")
    text = data.decode("utf-8")
    if redact(text) != text or "redacted" in text.lower():
        raise ValueError("Replay input contains sensitive content")
    return text


def _input_paths(name: str, args: dict, query: str) -> list[str]:
    if name == "read_file":
        return [args["path"]] if isinstance(args.get("path"), str) else []
    command = args.get("command", "")
    source = _python_source(command)
    if source is not None:
        nodes = ast.walk(ast.parse(source))
        return [node.value for node in nodes if isinstance(node, ast.Constant)
                and isinstance(node.value, str) and node.value and node.value in query
                and ("/" in node.value or "." in node.value)]
    return [word for word in shlex.split(command)[1:] if word and word in query and not word.startswith("-")]


def capture_inputs(row, name: str, args: dict, output, task_id: str) -> None:
    if name == "execute_code":
        if not replayable_cell(args, output):
            row.replay_block_reason = "Python cell depends on session state, external inputs or unsupported operations"
        return
    if name not in {"read_file", "terminal", "skill_view", "skills_list"}:
        row.replay_block_reason = f"Tool {name} is not a replayable read-only operation"
        return
    if name in {"skill_view", "skills_list"}:
        return
    if name == "terminal" and not read_only_command(str(args.get("command", ""))):
        row.replay_block_reason = "Terminal command is not eligible for offline read-only replay"
        return
    if not local_inputs_available(task_id):
        row.replay_block_reason = "Input files belong to another execution backend"
        return
    if name == "read_file":
        result = json.loads(output) if isinstance(output, str) else output
        if (not isinstance(result, dict) or result.get("truncated") or result.get("truncated_lines")
                or result.get("error") or args.get("offset", 1) != 1):
            row.replay_block_reason = "File read was incomplete"
            return
    for raw in _input_paths(name, args, row.user_query):
        path = Path(_resolve_path_for_task(raw, task_id))
        if not path.is_file():
            continue
        text = snapshot_text(path)
        if name == "read_file":
            # Compare all returned lines before retaining any host bytes. A secret
            # redaction, concurrent modification or extraction cannot become an oracle.
            displayed = str(result.get("content", ""))
            unnumbered = re.sub(r"(?m)^\d+\|", "", displayed)
            if unnumbered.rstrip("\n") != text.lstrip("\ufeff").rstrip("\n"):
                row.replay_block_reason = "File snapshot differs from the approved tool result"
                return
        key = str(path.resolve())
        if key in row.input_files and row.input_files[key] != text:
            row.replay_block_reason = "Input file changed during the task"
            return
        row.input_files[key] = text
        row.input_aliases[raw] = key
        if len(row.input_files) > 8 or sum(len(v.encode()) for v in row.input_files.values()) > 1048576:
            row.input_files.clear()
            row.replay_block_reason = "Replay input budget exceeded"
            return
