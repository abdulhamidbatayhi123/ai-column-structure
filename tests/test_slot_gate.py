"""Shared-account slot gate (AgentHub captain, 2026-11-30): before every push, count the account's LIVE kernels with the
shared live counter (~/kaggle_biopv/tools/slot_rule_live.py, Kaggle API list + per-kernel status), fail closed on any
lookup error, push only when it allows; keep a slot marker while the kernel runs, removed when it ends."""
import json

from kaggle import slots


def test_gate_allows_only_when_the_live_rule_says_ok(monkeypatch):
    monkeypatch.setattr(slots, "_live_decision", lambda: (True, {"n_active": 3}))
    assert slots.may_push() is True
    monkeypatch.setattr(slots, "_live_decision", lambda: (False, {"n_active": 5}))
    assert slots.may_push() is False


def test_gate_fails_closed_on_any_lookup_error(monkeypatch):
    def boom():
        raise RuntimeError("status lookup failed")
    monkeypatch.setattr(slots, "_live_decision", boom)
    assert slots.may_push() is False


def test_markers_are_written_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(slots, "MARKERS", tmp_path)
    slots.mark("p3b-ci-abc-full")
    m = tmp_path / "p3b-ci-abc-full.json"
    assert m.exists() and json.loads(m.read_text())["project"] == "ai-column-structure"
    slots.unmark("p3b-ci-abc-full")
    assert not m.exists()
    slots.unmark("never-marked")                         # removing an absent marker is harmless
