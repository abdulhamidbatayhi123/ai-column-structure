"""Make the repository root importable (package p3b) without installing into a shared venv."""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture(autouse=True)
def _restore_sys_path():
    """Give every test back the sys.path it started with: the chunk scripts (kaggle/pilot_chunk.py,
    train_chunk.py, generate_chunk.py) drop kaggle/ from sys.path when imported, which broke later tests'
    plain imports by test order (tests/test_syspath_isolation.py)."""
    saved = list(sys.path)
    yield
    sys.path[:] = saved


@pytest.fixture(autouse=True)
def _offline_slot_gate(monkeypatch, tmp_path):
    """Tests never ask the live Kaggle slot counter (kaggle/slots.py) and never write real slot markers: the gate
    allows every push and markers go to a temporary folder. tests/test_slot_gate.py overrides this stub."""
    try:
        from kaggle import slots
    except Exception:                                    # noqa: BLE001 (a test that cannot import kaggle/ needs no stub)
        return
    monkeypatch.setattr(slots, "_live_decision", lambda: (True, {"n_active": 0}))
    monkeypatch.setattr(slots, "MARKERS", tmp_path / "kaggle_slots")
