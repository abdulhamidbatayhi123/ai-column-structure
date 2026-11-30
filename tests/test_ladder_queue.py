"""The queue under the H3a ladder (R7, author's decision 4: rollout-only): with a pending (or final) record listing
fixes in results/h3a_gate.json, kaggle/train_chunk.py trains every cell at the base (job names unchanged) and gives it
the key's fixes (pilot["ladder"]) for its evaluations; kaggle/train_jobs.py adds one validation re-evaluation job per
set for each full-data cell of a projected arm or with a projected twin, on the trained weights; the H6 searches
depend on the base S cells."""
import importlib.util
import json
import pathlib
import sys

from p3b.train.cells import cells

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


def test_train_chunk_trains_the_base_cell_and_passes_the_gates_fixes(tmp_path, monkeypatch):
    tc = _load("train_chunk", monkeypatch)
    seen = {}
    monkeypatch.setattr(tc, "train_cell", lambda c, d, o, p, deadline=None, resume_from=None:
                        seen.update(cell=c, pilot=p) or pathlib.Path(o) / "x.json")
    tc.main(["--cell", "p3b-s-a-m303-full-s0", "--out", str(tmp_path / "o"), *_files(tmp_path)])
    assert seen["cell"].arm == "S" and seen["pilot"]["ladder"] == ["halve h"]


def test_train_jobs_under_a_ladder(monkeypatch):
    tj = _load("train_jobs", monkeypatch)
    cs = cells()
    jobs = tj.build_jobs(cs, kit_slug="o/kit")["jobs"] + tj.ladder_jobs(cs, LAD)
    names = {j["name"] for j in jobs}
    assert "p3b-s-a-m303-full-s0" in names and not any("-x" in n for n in names)
    rev = tj.ladder_jobs(cs, LAD)
    want = [c for c in cs if (c.system, c.material, c.size) == ("A", "MOF-303", "full")
            and (c.arm in ("S", "S-M", "S-Pi", "S-L") or c.evaluate_also)]
    assert len(rev) == 2 * len(want)                                          # validation and long validation
    for j in rev:
        cell, set_name = j["commands"][0][2], j["commands"][0][3]
        assert j["commands"][0][1] == "--evaluate" and set_name in ("validation", "long_validation")
        assert j["expect"] == [f"{cell}_{set_name}_x1.json"] and cell in j["depends_on"] and len(j["name"]) <= 50
        assert set(j["depends_on"]) <= names
    assert tj.ladder_jobs(cells(), {}) == []


def test_h6_searches_depend_on_the_base_s(monkeypatch):
    from kaggle.h6_jobs import h6_jobs
    from p3b import h6
    js = {j["name"]: j for j in h6_jobs(cells())}
    assert "p3b-s-a-m303-full-s0" in js[h6.search_job_name("S", 0, 0)]["depends_on"]
