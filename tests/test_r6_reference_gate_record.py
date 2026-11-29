"""R6 item 5: reference_gate.json from the existing reference-gate checks (scripts/check_reference_gate.py, p3b.gates):
{"<key>": "pass" | {"result": "fail", "criterion": str}} (the shape p3b/stats/analysis.py reads), every stored
trajectory of the key checked."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["production", "closure_integ", "closure_stored", "rate_identity", "fine_production", "entropy_gate",
         "floor_share"]


def _crg(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_reference_gate", ROOT / "scripts" / "check_reference_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake(mod, monkeypatch, bad=()):
    """Every gate function patched: file names in `bad` fail closure_stored, the rest pass."""
    g = mod.gates
    monkeypatch.setattr(g, "load_meta", lambda f: {"closure_max": 0.0})
    monkeypatch.setattr(g, "production_ready", lambda f: (True, ""))
    monkeypatch.setattr(g, "model_from_meta", lambda m: None)
    monkeypatch.setattr(g, "entropy_gate", lambda f, m: {"min_rate": 0.0, "passed": True, "tau_ref": 1e-9,
                                                         "tau_source": "x"})
    monkeypatch.setattr(g, "stored_closure", lambda f: 1.0 if Path(f).name in bad else 0.0)
    monkeypatch.setattr(g, "rate_identity_max", lambda f: 0.0)
    monkeypatch.setattr(g, "fine_production_min", lambda f: 0.0)
    monkeypatch.setattr(g, "floor_share", lambda f: 0.0)
    monkeypatch.setattr(g, "css_cycle", lambda f: 3)


def _tree(tmp_path):
    root = tmp_path / "study"
    for key, sets in (("A_MOF-303", ("train", "long_test")), ("B", ("train",))):
        for s in sets:
            (root / key / s).mkdir(parents=True)
            (root / key / s / f"{s}0.npz").write_bytes(b"")
    return root


def test_checks_name_the_registered_criteria(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    assert [c[0] for c in mod.checks(str(tmp_path / "x.npz"))] == NAMES


def test_record_per_key_lists_the_failed_criteria(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch, bad=("long_test0.npz",))
    root = _tree(tmp_path)
    out = tmp_path / "reference_gate.json"
    rec = mod.write_record(str(root), str(out))
    assert rec == {"A_MOF-303": {"result": "fail", "criterion": "closure_stored"}, "B": "pass"}
    assert json.loads(out.read_text()) == rec


def test_a_key_without_trajectories_fails(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    (tmp_path / "s" / "B").mkdir(parents=True)
    assert mod.record(str(tmp_path / "s")) == {"B": {"result": "fail", "criterion": "no stored trajectories"}}


def test_a_nan_fails_its_criterion(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    monkeypatch.setattr(mod.gates, "floor_share", lambda f: float("nan"))
    monkeypatch.setattr(mod.gates, "rate_identity_max", lambda f: 1.0)
    rec = mod.record(str(_tree(tmp_path)))
    assert rec["B"] == {"result": "fail", "criterion": "rate_identity, floor_share"}


def test_cli_record_mode(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    out = tmp_path / "rg.json"
    assert mod.cli(["--record", str(out), str(_tree(tmp_path))]) == 0
    assert json.loads(out.read_text())["B"] == "pass"
    assert mod.cli([str(_tree(tmp_path / "again") / "B" / "train")]) == 0     # the per-directory mode is kept


@pytest.mark.parametrize("bad", [("train0.npz",)])
def test_cli_record_mode_exits_nonzero_on_a_failure(monkeypatch, tmp_path, bad):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch, bad=bad)
    assert mod.cli(["--record", str(tmp_path / "rg.json"), str(_tree(tmp_path))]) == 1
