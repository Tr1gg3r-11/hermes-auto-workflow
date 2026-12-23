"""Run full Python control flow in Docker; broker each tool call on the host."""

import json
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from agent.memory_provider import spawn_context_thread
from hermes_ext.sandbox_validator import SandboxResult, SandboxValidator

_MAX_FRAME = 1024 * 1024

# Only this protocol shim touches stdin/stdout. Generated code has no host mounts,
# credentials or network. External work must cross the host's native tool dispatcher.
RUNNER = '''import contextlib, importlib.util, json, sys
wire = sys.stdout
def send(value):
    wire.write(json.dumps(value, ensure_ascii=False) + '\\n')
    wire.flush()
def call_tool(name, args):
    send({'type': 'call', 'tool': name, 'args': args})
    reply = json.loads(sys.stdin.readline())
    if not reply.get('ok'):
        raise RuntimeError(reply.get('error', 'Tool call refused'))
    value = reply.get('result')
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value
request = json.loads(sys.stdin.readline())
with contextlib.redirect_stdout(sys.stderr):
    spec = importlib.util.spec_from_file_location('workflow', '/workspace/skill/scripts/distilled_run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = module.run(request['query'], request['params'], call_tool)
send({'type': 'result', 'output': output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)})
'''


class _Frames:
    def __init__(self, stream):
        self.stream = stream
        self.queue: queue.Queue = queue.Queue(maxsize=8)
        self.stop = threading.Event()
        self.error = ""
        self.thread = spawn_context_thread(self._read, name="hermes-workflow-protocol")

    def _read(self) -> None:
        while not self.stop.is_set():
            line = self.stream.readline(_MAX_FRAME + 1)
            if len(line) > _MAX_FRAME:
                self.error = "Workflow protocol frame exceeds 1 MiB"
                return
            while not self.stop.is_set():
                try:
                    self.queue.put(line, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if not line:
                return

    def next(self, deadline: float) -> dict | None:
        if self.error:
            raise ValueError(self.error)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("Workflow computation timed out")
        try:
            line = self.queue.get(timeout=min(remaining, 0.1))
        except queue.Empty:
            return None
        if not line:
            raise ValueError("Workflow exited without a result")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("Invalid workflow protocol object")
        return value


class WorkflowSandbox(SandboxValidator):
    def execute(self, skill_dir: Path, query: str, params: dict, call_tool: Callable,
                allowed_tools: set[str], *, max_calls: int = 100) -> SandboxResult:
        self.query, self.params = query, params
        self.call_tool, self.allowed_tools, self.max_calls = call_tool, allowed_tools, max_calls
        return self.run(skill_dir, ["python", "-u", "-c", RUNNER])

    def _bounded_run(self, cmd: list[str]) -> SandboxResult:
        cmd.insert(cmd.index("run") + 1, "-i")
        with tempfile.TemporaryFile() as stderr:
            child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
            assert child.stdin is not None and child.stdout is not None
            frames = _Frames(child.stdout)
            frames.thread.start()
            try:
                self._send(child, {"query": self.query, "params": self.params})
                return self._exchange(child, frames, stderr)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                return SandboxResult(False, stderr=str(exc))
            finally:
                frames.stop.set()
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
                frames.thread.join(timeout=2)
                child.stdin.close()
                child.stdout.close()

    @staticmethod
    def _send(child, value: dict) -> None:
        data = (json.dumps(value, ensure_ascii=False) + "\n").encode()
        if len(data) > _MAX_FRAME:
            raise ValueError("Tool response exceeds the workflow input budget")
        errors = []

        def write() -> None:
            try:
                child.stdin.write(data)
                child.stdin.flush()
            except (OSError, ValueError) as exc:
                errors.append(exc)

        writer = spawn_context_thread(write, name="hermes-workflow-input")
        writer.start()
        writer.join(timeout=5)
        if writer.is_alive():
            raise ValueError("Workflow stopped consuming tool responses")
        if errors:
            raise ValueError("Workflow input pipe closed") from errors[0]

    def _exchange(self, child, frames: _Frames, stderr) -> SandboxResult:
        deadline, calls = time.monotonic() + self.config.timeout, 0
        while True:
            if stderr.tell() > 65536:
                raise ValueError("Workflow diagnostic output exceeded 64 KiB")
            frame = frames.next(deadline)
            if frame is None:
                continue
            if frame.get("type") == "result":
                output = frame.get("output")
                if not isinstance(output, str) or len(output) > self.config.max_trace_chars:
                    raise ValueError("Workflow returned an invalid or oversized answer")
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
                return SandboxResult(child.returncode == 0, stdout=output, returncode=child.returncode)
            if frame.get("type") != "call" or frame.get("tool") not in self.allowed_tools:
                raise ValueError("Workflow requested a tool outside its validated capabilities")
            if not isinstance(frame.get("args"), dict) or calls >= self.max_calls:
                raise ValueError("Invalid tool arguments or workflow tool budget exhausted")
            calls += 1
            started = time.monotonic()
            result = self.call_tool(frame["tool"], frame["args"])
            # Native tools own their approval and timeout policies. Do not kill a
            # host-side write midway because the orchestration compute budget elapsed.
            deadline += time.monotonic() - started
            self._send(child, {"ok": True, "result": result})
