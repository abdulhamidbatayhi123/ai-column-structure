"""R6 item 5: reference_gate.json from the existing reference-gate checks (scripts/check_reference_gate.py, p3b.gates):
{"<key>": "pass" | {"result": "fail", "criterion": str}} (the shape p3b/stats/analysis.py reads), every stored
trajectory of the key checked, plus the two study-level criteria of PREREG 5.3 (R6 item 20): the Paper 1 limit at
N_z = 2048 (verify/results_v1_2048.json, system A) and grid convergence (results/timing_reference.json, Paper 1's
2 % criterion on the grid pairs at the study's N_z)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["production", "closure_integ", "closure_stored", "rate_identity", "fine_production", "entropy_gate"]
# floor_share is reported, not a criterion (PREREG 5.3: "with the share below it reported"; review M6)


def _crg(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_reference_gate", ROOT / "scripts" / "check_reference_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V1_OK = {"N": 2048, "max_rel_diff_c": 1e-9, "max_rel_diff_q": 5e-9, "max_abs_diff_T_K": 1e-7,
         "bounds": {"c": 2e-9, "q": 1e-8, "T_K": 2e-7}}


def _timing(values=None, nz=(2048, 1024)):
    v = {"A_MOF-303": 1e-5, "A_Al-fumarate": 1e-5, "B": 3e-5, **(values or {})}
    gc = [{"system": "A", "material": "MOF-303", "N_coarse": 1024, "N_fine": 2048, "value": v["A_MOF-303"]},
          {"system": "A", "material": "Al-fumarate", "N_coarse": 1024, "N_fine": 2048, "value": v["A_Al-fumarate"]},
          {"system": "B", "material": None, "N_coarse": 512, "N_fine": 1024, "value": v["B"]},
          {"system": "A", "material": "MOF-303", "N_coarse": 512, "N_fine": 1024, "value": 0.5}]   # not at N_z
    gc = [dict(g, physics="R3") for g in gc]          # the current reference physics (tests/test_timing_r3.py)
    return {"physics": "R3", "data_cost_decision": {"N_z_A": nz[0], "N_z_B": nz[1]}, "grid_convergence": gc}


def _study_level(mod, monkeypatch, tmp_path, timing=None, v1=None, contingency="missing"):
    """The study-level inputs written to tmp_path and pointed at (passing unless given); None for a missing file."""
    paths = {}
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name, doc in (("timing", _timing() if timing is None else timing), ("v1", V1_OK if v1 is None else v1),
                      ("contingency", contingency)):
        p = tmp_path / f"{name}.json"
        if doc != "missing":
            p.write_text(json.dumps(doc))
        paths[name] = str(p)
    monkeypatch.setattr(mod, "TIMING", paths["timing"])
    monkeypatch.setattr(mod, "V1", paths["v1"])
    monkeypatch.setattr(mod, "CONTINGENCY", paths["contingency"])


def _fake(mod, monkeypatch, bad=(), tmp_path=None):
    """Every gate function patched: file names in `bad` fail closure_stored, the rest pass; the study-level inputs
    (Paper 1 limit, grid convergence) passing."""
    import tempfile
    _study_level(mod, monkeypatch, Path(tmp_path or tempfile.mkdtemp()))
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
    monkeypatch.setattr(mod.gates, "rate_identity_max", lambda f: float("nan"))
    rec = mod.record(str(_tree(tmp_path)))
    assert rec["B"] == {"result": "fail", "criterion": "rate_identity"}


def test_floor_share_is_reported_not_failed(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    monkeypatch.setattr(mod.gates, "floor_share", lambda f: 0.5 if "long_test" in str(f) else 0.02)
    out = tmp_path / "reference_gate.json"
    rec = mod.write_record(str(_tree(tmp_path)), str(out))
    assert rec == {"A_MOF-303": "pass", "B": "pass"}
    info = json.loads((tmp_path / "reference_gate_info.json").read_text())
    assert info == {"A_MOF-303": {"floor_share_max": 0.5, "n_files": 2}, "B": {"floor_share_max": 0.02, "n_files": 1}}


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


def test_the_paper1_limit_fails_the_system_a_keys(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    _study_level(mod, monkeypatch, tmp_path, v1=dict(V1_OK, max_rel_diff_q=2e-8))
    rec = mod.record(str(_tree(tmp_path)))
    assert rec == {"A_MOF-303": {"result": "fail", "criterion": "paper1_limit"}, "B": "pass"}
    _study_level(mod, monkeypatch, tmp_path, v1=dict(V1_OK, N=1024))           # not the limit at N_z = 2048
    assert mod.record(str(_tree(tmp_path / "b")))["A_MOF-303"]["criterion"] == "paper1_limit"


def test_grid_convergence_fails_the_key_whose_pair_at_n_z_exceeds_two_percent(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch, bad=("long_test0.npz",))
    _study_level(mod, monkeypatch, tmp_path, timing=_timing({"B": 0.03}))
    rec = mod.record(str(_tree(tmp_path)))
    assert rec == {"A_MOF-303": {"result": "fail", "criterion": "closure_stored"},
                   "B": {"result": "fail", "criterion": "grid_convergence"}}


def test_a_key_without_a_grid_pair_at_its_n_z_fails(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    _study_level(mod, monkeypatch, tmp_path, timing=_timing(nz=(4096, 1024)))  # no pair reaches 4096
    assert mod.record(str(_tree(tmp_path)))["A_MOF-303"] == {"result": "fail", "criterion": "grid_convergence"}


def test_missing_study_level_files_fail_their_criteria(monkeypatch, tmp_path):
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    _study_level(mod, monkeypatch, tmp_path, timing="missing", v1="missing")
    rec = mod.record(str(_tree(tmp_path)))
    assert rec == {"A_MOF-303": {"result": "fail", "criterion": "paper1_limit, grid_convergence"},
                   "B": {"result": "fail", "criterion": "grid_convergence"}}


def test_the_repositorys_own_records(monkeypatch, tmp_path):
    """verify/results_v1_2048.json as committed passes the Paper 1 limit. results/timing_reference.json passes grid
    convergence at the design's N_z (A 2048, B 1024) only once it carries the current physics tag: the committed
    pre-R3 file (kernels at ccb5b67 and d222a54) is refused until the R3 re-measurement is merged."""
    mod = _crg(monkeypatch)
    r3 = json.loads((ROOT / "results" / "timing_reference.json").read_text()).get("physics") == "R3"
    for name, value in mod.study_level().items():
        assert value == ([] if r3 else ["grid_convergence"]), (name, value)


def test_grid_convergence_uses_contingency_step_1s_grid(monkeypatch, tmp_path):
    """Review minor 3: after one halving A's grid is 1024, so its pair (512, 1024) counts (here 0.5: fails)."""
    mod = _crg(monkeypatch)
    _fake(mod, monkeypatch)
    _study_level(mod, monkeypatch, tmp_path, contingency={"steps": [1], "halvings": 1})
    rec = mod.record(str(_tree(tmp_path)))
    assert rec["A_MOF-303"] == {"result": "fail", "criterion": "grid_convergence"}
    _study_level(mod, monkeypatch, tmp_path / "x", contingency={"steps": []})
    assert mod.record(str(_tree(tmp_path / "x")))["A_MOF-303"] == "pass"
