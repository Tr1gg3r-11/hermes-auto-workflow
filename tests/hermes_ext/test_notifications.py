"""Learning progress must survive turn teardown without borrowing another turn's identity."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from gateway import local_viewer_events
from gateway.config import Platform
from gateway.session_events import SessionEvents
from hermes_ext import tracer
from hermes_ext.config import ExtensionConfig
from hermes_ext.events import emit_event
from tests.gateway.test_local_viewer_events_turn import _turn


def _schedule(monkeypatch, tmp_path, turn, agent):
    pending = []
    monkeypatch.setattr(tracer, "load_settings", lambda: ExtensionConfig(tmp_path, mode="full", trace=True))
    monkeypatch.setattr(tracer, "schedule_distillation", lambda cfg, notify=None: pending.append(notify))
    previous = local_viewer_events.wire(turn, agent)
    with tracer.trace_turn(agent, "read order and write report", "test-session") as trace:
        trace.result = {"completed": True, "final_response": "done"}
    local_viewer_events.restore(agent, previous)
    return pending[0]


def test_learning_messages_survive_turn_end_and_render_in_idle_cli(tmp_path, monkeypatch, capsys):
    from hermes_cli.gateway_chat_view import GatewayChatView

    frames, leaked = [], []
    stream = SessionEvents()
    stream.observers.add(lambda frame: frames.append(frame))
    live = SimpleNamespace(event_stream=stream, tool_progress_mode=None)
    turn = _turn(Platform.LOCAL, [], live=live)
    agent = SimpleNamespace(_print_fn=None, _emit_status=leaked.append)
    notify = _schedule(monkeypatch, tmp_path, turn, agent)
    # A later turn may be active when learning completes. Its identity must not leak into the event.
    stream.execution = {"admission_id": "next-turn", "execution_generation": 2}
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(emit_event, tmp_path, "distilling", "[自动学习] 正在生成并验证脚本",
                      skill="auto-demo", notify=notify).result(timeout=10)
        worker.submit(emit_event, tmp_path, "ready", "[自动学习] 脚本已通过回放",
                      skill="auto-demo", notify=notify).result(timeout=10)
    assert leaked == []
    assert len(frames) == 2
    view = GatewayChatView(None, {"stored_session_id": "s"})
    for frame in frames:
        params = frame["params"]
        assert params["session_id"] == "s" and params["type"] == "status.update"
        assert not {"admission_id", "execution_generation", "authority_epoch"} & params.keys()
        view._dispatch_event(params["type"], params.get("admission_id"), params["payload"])
    output = capsys.readouterr()
    assert "正在生成并验证脚本" in output.out + output.err
    assert "脚本已通过回放" in output.out + output.err
    rows = [json.loads(line) for line in (tmp_path / "traces/learning_events.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["distilling", "ready"]


@pytest.mark.parametrize("retire", [False, True])
def test_learning_callback_stays_with_its_original_session(tmp_path, monkeypatch, retire):
    frames, other_frames = [], []
    first, other = SessionEvents(), SessionEvents()
    first.observers.add(lambda frame: frames.append(frame))
    other.observers.add(lambda frame: other_frames.append(frame))
    live = SimpleNamespace(event_stream=first, tool_progress_mode=None)
    turn = _turn(Platform.LOCAL, [], live=live)
    agent = SimpleNamespace(_print_fn=None, _emit_status=lambda _: None)
    notify = _schedule(monkeypatch, tmp_path, turn, agent)
    second_turn = _turn(Platform.LOCAL, [], live=SimpleNamespace(event_stream=other, tool_progress_mode=None))
    local_viewer_events.wire(second_turn, agent)
    if retire:
        turn._approval_owner[0].sessions["s"] = SimpleNamespace(event_stream=other)
    notify("[自动学习] 后台完成")
    assert len(frames) == (0 if retire else 1)
    assert other_frames == []


@pytest.mark.parametrize("blocked", ["suppress_status_output", "muted_turn", "retired_authority", "retired_session"])
def test_background_learning_respects_visibility_and_session_lifetime(tmp_path, monkeypatch, blocked):
    frames = []
    stream = SessionEvents()
    stream.observers.add(lambda frame: frames.append(frame))
    turn = _turn(Platform.LOCAL, [], live=SimpleNamespace(event_stream=stream, tool_progress_mode=None))
    agent = SimpleNamespace(_print_fn=None, _emit_status=lambda _: None)
    if blocked == "suppress_status_output":
        agent.suppress_status_output = True
    if blocked == "muted_turn":
        turn._ctx.mute_notification_reply = True
    notify = _schedule(monkeypatch, tmp_path, turn, agent)
    authority = turn._approval_owner[0]
    if blocked == "retired_authority":
        authority.retired = True
    if blocked == "retired_session":
        authority.retired_local = {"s"}
    notify("[自动学习] 后台完成")
    assert frames == []
