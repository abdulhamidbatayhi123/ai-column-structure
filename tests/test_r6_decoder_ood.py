"""R6 item 8: H5's decoder check applies every criterion of PREREG 5.1 to the OOD set with the study autoencoders
(the full-data autoencoders, every seed). One job per A-primary full-data study autoencoder (beside the floor jobs)
writes <ae job>_decoder_gate_ood.json; p3b.records merges them into decoder_gate_ood.json, {key: gate} in the format
of cells.gate_ae's "gate" dict (the worst seed per criterion, passed only if every seed passed, plus by_seed)."""
import importlib.util
import json
import pathlib
import shutil
import sys

import pytest

from test_review_fixes_plan4 import QUICK, _cp, study  # noqa: F401  (fixture)

from p3b.train.cells import LEARNED_WITH_AE, Cell, ae_job_name, cells, sensitivity_cells

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEY = "A_MOF-303"
GATE_KEYS = {"field_nrmse", "field_nrmse_per_field", "field_nrmse_channels", "outlet_c", "outlet_T", "balance_N",
             "balance_E", "passed"}


def _load(name, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _full_primary_aes():
    return sorted({ae_job_name(c) for c in cells() if c.arm in LEARNED_WITH_AE and c.size == "full"
                   and (c.system, c.material) == ("A", "MOF-303")})


def test_one_decoder_ood_job_per_full_data_a_primary_study_autoencoder(monkeypatch):
    tj = _load("train_jobs", monkeypatch)
    jobs = tj.evaluation_jobs(cells() + sensitivity_cells(), kit_slug="o/kit")["jobs"]
    dec = {j["name"]: j for j in jobs if "--decoder-ood" in j["commands"][0]}
    want = {f"{ae}-decood": ae for ae in _full_primary_aes()}
    assert set(dec) == set(want) and len(want) == 5
    for n, ae in want.items():
        j = dec[n]
        assert j["commands"] == [["kaggle/train_chunk.py", "--decoder-ood", ae, "--out", "OUT"]]
        assert j["depends_on"] == [ae] and j["expect"] == [f"{ae}_decoder_gate_ood.json"]
        assert j["system"] == "evaluate" and len(n) <= 50


@pytest.fixture(scope="module")
def ostudy(study, tmp_path_factory):  # noqa: F811
    d = tmp_path_factory.mktemp("ost")
    shutil.copytree(study / "train", d / "train")
    shutil.copytree(study / "test", d / "ood")
    return d


@pytest.fixture(scope="module")
def ae_input(ostudy, tmp_path_factory):
    from p3b.train.cells import train_cell
    inp = tmp_path_factory.mktemp("oinp")
    train_cell(Cell("U", "A", "MOF-303", "full", 0), str(ostudy), str(inp / "ae-kernel"), _cp(), quick=QUICK)
    return inp


def test_decoder_ood_cell_scores_the_study_autoencoder_on_ood(ostudy, ae_input, tmp_path):
    from p3b.train.cells import _ae_file, _sha, decoder_ood_cell
    c = Cell("S", "A", "MOF-303", "full", 0)
    pilot = dict(_cp(), ae_input_root=str(ae_input))
    out = decoder_ood_cell(c, str(ostudy), str(tmp_path / "o"), pilot, {KEY: "pass"}, quick=QUICK)
    assert out.name == f"{ae_job_name(c)}_decoder_gate_ood.json"
    doc = json.loads(out.read_text())
    assert doc["key"] == KEY and doc["seed"] == 0 and doc["set"] == "ood" and doc["n_traj"] == 1
    assert doc["autoencoder"]["sha256"] == _sha(next(ae_input.rglob(_ae_file(c))))
    assert set(doc["gate"]) == GATE_KEYS
    with pytest.raises(PermissionError, match="H3a"):
        decoder_ood_cell(c, str(ostudy), str(tmp_path / "p"), pilot, {KEY: "pending"}, quick=QUICK)


def _gate(f, oc, ok):
    return {"field_nrmse": f, "field_nrmse_per_field": [f, f / 2, f / 4], "field_nrmse_channels": f,
            "outlet_c": oc, "outlet_T": 0.001, "balance_N": 0.002, "balance_E": 0.003, "passed": ok}


def test_merge_takes_the_worst_seed_per_criterion(tmp_path):
    from p3b.records import write_decoder_gate_ood
    paths = []
    for s, (f, oc, ok) in enumerate([(0.01, 0.03, False), (0.015, 0.001, True)]):
        p = tmp_path / f"s{s}.json"
        p.write_text(json.dumps({"key": KEY, "seed": s, "gate": _gate(f, oc, ok)}))
        paths.append(p)
    out = tmp_path / "decoder_gate_ood.json"
    rec = write_decoder_gate_ood(out, paths)
    g = rec[KEY]
    assert g["field_nrmse"] == 0.015 and g["outlet_c"] == 0.03 and g["passed"] is False
    assert g["field_nrmse_per_field"] == [0.015, 0.0075, 0.00375]
    assert set(g["by_seed"]) == {"0", "1"} and GATE_KEYS <= set(g)
    assert json.loads(out.read_text()) == rec


def test_merge_refuses_a_seed_twice(tmp_path):
    from p3b.records import merge_decoder_gate_ood
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"key": KEY, "seed": 0, "gate": _gate(0.01, 0.01, True)}))
    with pytest.raises(ValueError, match="twice"):
        merge_decoder_gate_ood([p, p])


def test_train_chunk_decoder_ood_entry_point(tmp_path, monkeypatch):
    tc = _load("train_chunk", monkeypatch)
    seen = {}
    monkeypatch.setattr(tc, "decoder_ood_cell", lambda c, d, o, p, g: seen.update(cell=c, pilot=p, gate=g)
                        or pathlib.Path(o) / "x.json")
    th = {"kappa": 1e-3, "tau_S": 2e-6, "violation_N": 1e-5, "violation_E": 1e-5}
    pilot = {"lr": {"S": 1e-3}, "iterations": 10, "h_steps": {KEY: 2}, "K": {}, "thresholds": {KEY: th}}
    files = {"pilot": pilot, "choice": {KEY: {"decoder": "mlp", "d": 16}}, "gate": {KEY: "pass"}}
    for k, v in files.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
    ae = _full_primary_aes()[0]
    tc.main(["--decoder-ood", ae, "--out", str(tmp_path / "out"), "--pilot", str(tmp_path / "pilot.json"),
             "--decoder-choice", str(tmp_path / "choice.json"), "--gate", str(tmp_path / "gate.json")])
    assert ae_job_name(seen["cell"]) == ae and seen["gate"] == {KEY: "pass"} and seen["pilot"]["d"] == 16
