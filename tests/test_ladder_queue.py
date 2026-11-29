"""The queue reruns the projected arms under the H3a ladder (review M1 (a)): with a pending (or final) record listing
fixes in results/h3a_gate.json, kaggle/train_chunk.py resolves the retrained cells' -x<n> job names and gives every
cell the key's fixes (pilot["ladder"], for U+proj and U+F+proj); kaggle/train_jobs.py builds the retrained cells'
training jobs and one validation re-evaluation job per set for each cell with a projected twin (U, U+F: their weights,
not retrained); the H6 searches depend on the retrained S cells."""
import importlib.util
import json
import pathlib
import sys

from p3b.train.cells import Cell, cells, job_name

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEY = "A_MOF-303"
LAD = {KEY: ["halve h"]}


def _load(name, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _files(tmp_path):
    th = {"kappa": 1e-3, "tau_S": 2e-6, "violation_N": 1e-5, "violation_E": 1e-5}
    pilot = {"lr": {"S": 1e-3}, "iterations": 10, "h_steps": {KEY: 2}, "K": {}, "thresholds": {KEY: th}}
    files = {"pilot": pilot, "choice": {KEY: {"decoder": "mlp", "d": 16}},
             "gate": {KEY: {"record": "pending", "fixes": ["halve h"]}}}
    for k, v in files.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
    return ["--pilot", str(tmp_path / "pilot.json"), "--decoder-choice", str(tmp_path / "choice.json"),
            "--gate", str(tmp_path / "gate.json")]


def test_train_chunk_trains_the_retrained_cell_under_the_gates_fixes(tmp_path, monkeypatch):
    tc = _load("train_chunk", monkeypatch)
    seen = {}
    monkeypatch.setattr(tc, "train_cell", lambda c, d, o, p, deadline=None, resume_from=None:
                        seen.update(cell=c, pilot=p) or pathlib.Path(o) / "x.json")
    name = job_name(Cell("S", "A", "MOF-303", "full", 0, ladder=("halve h",)))
    tc.main(["--cell", name, "--out", str(tmp_path / "o"), *_files(tmp_path)])
    assert seen["cell"].ladder == ("halve h",) and seen["pilot"]["ladder"] == ["halve h"]
    seen.clear()
    tc.main(["--cell", "p3b-u-a-m303-full-s0", "--out", str(tmp_path / "o"), *_files(tmp_path)])
    assert seen["cell"].ladder == () and seen["pilot"]["ladder"] == ["halve h"]     # U+proj's validation rows


def test_train_jobs_under_a_ladder(monkeypatch):
    tj = _load("train_jobs", monkeypatch)
    cs = cells(ladder=LAD)
    jobs = tj.build_jobs(cs, kit_slug="o/kit")["jobs"] + tj.ladder_jobs(cs, LAD)
    names = {j["name"] for j in jobs}
    assert "p3b-s-a-m303-full-s0-x1" in names and "p3b-s-a-m303-full-s0" not in names
    assert "p3b-s-b-full-s0" in names                                         # B has no fixes
    rev = [j for j in tj.ladder_jobs(cs, LAD)]
    twins = [c for c in cs if c.evaluate_also and c.system == "A" and c.material == "MOF-303"]
    assert len(rev) == 2 * len(twins)                                          # validation and long validation
    for j in rev:
        cell, set_name = j["commands"][0][2], j["commands"][0][3]
        assert j["commands"][0][1] == "--evaluate" and set_name in ("validation", "long_validation")
        assert j["expect"] == [f"{cell}_{set_name}.json"] and cell in j["depends_on"] and len(j["name"]) <= 50
        assert set(j["depends_on"]) <= names
    assert tj.ladder_jobs(cells(), {}) == []


def test_h6_searches_depend_on_the_retrained_s(monkeypatch):
    from kaggle.h6_jobs import h6_jobs
    from p3b import h6
    js = {j["name"]: j for j in h6_jobs(cells(ladder=LAD))}
    s0 = js[h6.search_job_name("S", 0, 0)]
    assert "p3b-s-a-m303-full-s0-x1" in s0["depends_on"]
