"""The Clustox send-only cycle: replies first, then approved email, nothing else."""

import asyncio
import importlib.util
from types import SimpleNamespace

import pytest

from sellbird.paths import PROJECT_ROOT


@pytest.fixture
def cs(monkeypatch):
    spec = importlib.util.spec_from_file_location("cs", PROJECT_ROOT / "scripts" / "clustox_send.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.notes = []

    async def no_sync(config, state):
        return False

    async def note(state, reason):
        mod.notes.append(reason)

    monkeypatch.setattr(mod, "sync_sending_mode", no_sync)
    monkeypatch.setattr(mod, "record_send_phase", note)
    monkeypatch.setattr(mod, "in_quiet_hours", lambda config: False)
    monkeypatch.setattr(mod, "sends_through_quiet_hours", lambda config: True)
    return mod


class Agent:
    def __init__(self, result=True):
        self.result, self.calls = result, 0
        self.is_native, self.cold_only, self.due = True, False, True

    async def run(self):
        self.calls += 1
        return self.result

    async def cold_due_in_window(self):
        return self.due


class FakeBrain:
    def __init__(self, problem="", paused=""):
        self.problem, self.paused_reason = problem, paused

    async def preflight(self):
        return self.problem


def _config(require_approval=True):
    return SimpleNamespace(channels=SimpleNamespace(email=SimpleNamespace(require_approval=require_approval)))


def _run(cs, config=None, brain=None, handler=None, sender=None):
    config = config or _config()
    brain = brain or FakeBrain()
    handler = handler or Agent()
    sender = sender or Agent()
    out = asyncio.run(cs.cycle(config, None, brain, handler, sender))
    return out, handler, sender


def test_reads_replies_then_sends(cs):
    out, handler, sender = _run(cs)
    assert out == "sent"
    assert (handler.calls, sender.calls) == (1, 1)
    assert cs.notes == [""]


def test_unread_replies_hold_sending(cs):
    out, handler, sender = _run(cs, handler=Agent(result=False))
    assert out == "held"
    assert sender.calls == 0
    assert cs.notes and cs.notes[0]


def test_paused_brain_after_reading_holds_sending(cs):
    out, _, sender = _run(cs, brain=FakeBrain(paused="quota"))
    assert out == "held" and sender.calls == 0


def test_unusable_brain_reads_and_sends_nothing(cs):
    out, handler, sender = _run(cs, brain=FakeBrain(problem="not logged in"))
    assert out == "brain"
    assert (handler.calls, sender.calls) == (0, 0)


def test_refuses_on_autopilot(cs):
    out, handler, sender = _run(cs, config=_config(require_approval=False))
    assert out == "autopilot"
    assert (handler.calls, sender.calls) == (0, 0)


def test_quiet_hours_send_only_cold_email_that_is_due(cs, monkeypatch):
    monkeypatch.setattr(cs, "in_quiet_hours", lambda config: True)
    sender = Agent()
    out, _, sender = _run(cs, sender=sender)
    assert out == "sent" and sender.cold_only is True

    idle = Agent()
    idle.due = False
    out, handler, idle = _run(cs, sender=idle)
    assert out == "nothing due" and (handler.calls, idle.calls) == (0, 0)


def test_quiet_hours_without_recipient_windows_do_nothing(cs, monkeypatch):
    monkeypatch.setattr(cs, "in_quiet_hours", lambda config: True)
    monkeypatch.setattr(cs, "sends_through_quiet_hours", lambda config: False)
    out, handler, sender = _run(cs)
    assert out == "quiet" and (handler.calls, sender.calls) == (0, 0)


def test_skips_while_another_loop_holds_the_lock(cs, monkeypatch):
    monkeypatch.setattr(cs, "hold_loop_lock", lambda: None)
    assert asyncio.run(cs.main()) == "busy"
