"""R6 item 11 (PREREG 5, Cost): the batched throughput and the latency of every arm, measured once per arm in the final
kernel with p3b.eval.cost's functions: one cost job per (system and material, arm) on the full-data seed-0 cell,
alone in its Kaggle session (never packed) on 4 threads, writing <cell job>_cost.json; p3b.records merges them into
cost.json {"<key>": {"<arm or C@grid>": throughput}} and cost_latency.json of the same shape (the shapes
p3b/stats/analysis.py reads)."""
import importlib.util
import json
import pathlib
import shutil
import sys

import pytest

from test_review_fixes_plan4 import QUICK, _cp, study  # noqa: F401  (fixture)

from p3b.train.cells import Cell, cells, job_name, sensitivity_cells

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEY = "A_MOF-303"


def _load(name, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _busy(n):
    s = 0.0
    for i in range(200_000 + n):
        s += i * 1e-9
    return s


def test_parallel_throughput_takes_one_callable_per_trajectory():
    import functools
    from p3b.eval.cost import parallel_throughput
    runs = [functools.partial(_busy, i) for i in range(3)]
    thr, cpu = parallel_throughput(runs, n_procs=3, n_cycles=2, workers=1)
    assert cpu > 0 and thr == pytest.approx(6 / cpu, rel=1e-12)
    with pytest.raises(ValueError, match="n_procs"):
        parallel_throughput(runs, n_procs=4, n_cycles=2, workers=1)


def test_one_cost_job_per_key_and_arm_alone_on_four_threads(monkeypatch):
    tj = _load("train_jobs", monkeypatch)
    cs = cells() + sensitivity_cells()
    jobs = tj.evaluation_jobs(cs, kit_slug="o/kit")["jobs"]
    cost = {j["name"]: j for j in jobs if "--cost" in j["commands"][0]}
    want = {}
    for c in cells():
        if c.size == "full" and c.seed == 0:
            want[f"{job_name(c)}-cost"] = c
    assert set(cost) == set(want)
    names = {j["name"] for j in jobs}
    for n, c in want.items():
        j = cost[n]
        assert j["commands"] == [["kaggle/train_chunk.py", "--cost", job_name(c), "--out", "OUT"]]
        assert j["expect"] == [f"{job_name(c)}_cost.json"] and j["threads"] == 4 and j["alone"] is True
        assert job_name(c) in j["depends_on"] and set(j["depends_on"]) <= names and len(n) <= 50


def test_cost_jobs_are_never_packed(monkeypatch):
    rq = _load("run_queue", monkeypatch)
    jobs = [{"name": f"j{i}", "commands": [["x.py", "OUT"]], "expect": ["a"], "threads": 1} for i in range(3)]
    jobs.append({"name": "c", "commands": [["y.py", "OUT"]], "expect": ["b"], "threads": 4, "alone": True,
                 "depends_on": ["j0"]})
    out = rq.pack_jobs(jobs, 4)
    alone = [j for j in out if j["name"] == "c"]
    assert alone == [jobs[-1]]
    assert all("c" not in [m["name"] for m in j.get("members", ())] for j in out)


@pytest.fixture(scope="module")
def cstudy(study, tmp_path_factory):  # noqa: F811
    d = tmp_path_factory.mktemp("cst")
    shutil.copytree(study / "train", d / "train")
    shutil.copytree(study / "test", d / "long_test")
    return d


def test_cost_cell_measures_a_learned_arm_and_its_projected_twin(cstudy, tmp_path):
    from p3b.train.cells import cost_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0, ("U+proj",))
    train_cell(c, str(cstudy), str(tmp_path), _cp(), quick=QUICK)
    out = cost_cell(c, str(cstudy), str(tmp_path), _cp(), {KEY: "pass"}, quick=QUICK)
    assert out.name == f"{job_name(c)}_cost.json"
    doc = json.loads(out.read_text())
    assert doc["key"] == KEY and doc["arm"] == "U" and doc["set"] == "long_test" and doc["threads"] == 4
    assert set(doc["cost"]) == {"U", "U+proj"}
    for v in doc["cost"].values():
        assert set(v) == {"throughput", "latency"} and v["throughput"] > 0 and v["latency"] > 0
    with pytest.raises(PermissionError, match="H3a"):
        cost_cell(c, str(cstudy), str(tmp_path), _cp(), {}, quick=QUICK)


def test_cost_cell_measures_each_solver_grid_in_parallel_processes(cstudy, tmp_path):
    from p3b.train.cells import cost_cell
    c = Cell("C", "A", "MOF-303", "full", 0)
    out = cost_cell(c, str(cstudy), str(tmp_path), _cp(), {KEY: "pass"}, quick=dict(QUICK, grids=[8], cost_workers=1))
    doc = json.loads(out.read_text())
    assert set(doc["cost"]) == {"C@8"}
    assert doc["cost"]["C@8"]["throughput"] > 0 and doc["cost"]["C@8"]["latency"] > 0


def test_merge_cost(tmp_path):
    from p3b.records import write_cost
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"key": KEY, "arm": "U", "cost": {"U": {"throughput": 10.0, "latency": 0.1},
                                                             "U+proj": {"throughput": 5.0, "latency": 0.2}}}))
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"key": KEY, "arm": "C", "cost": {"C@32": {"throughput": 1.0, "latency": 2.0}}}))
    out = tmp_path / "cost.json"
    thr, lat = write_cost(out, [a, b])
    assert thr == {KEY: {"U": 10.0, "U+proj": 5.0, "C@32": 1.0}}
    assert lat == {KEY: {"U": 0.1, "U+proj": 0.2, "C@32": 2.0}}
    assert json.loads(out.read_text()) == thr and json.loads((tmp_path / "cost_latency.json").read_text()) == lat
    with pytest.raises(ValueError, match="twice"):
        write_cost(tmp_path / "x.json", [a, a])


def test_train_chunk_cost_entry_point(tmp_path, monkeypatch):
    tc = _load("train_chunk", monkeypatch)
    seen = {}
    monkeypatch.setattr(tc, "cost_cell", lambda c, d, o, p, g, weights_from=None:
                        seen.update(cell=c, gate=g, w=weights_from) or pathlib.Path(o) / "x.json")
    th = {"kappa": 1e-3, "tau_S": 2e-6, "violation_N": 1e-5, "violation_E": 1e-5}
    pilot = {"lr": {"S": 1e-3}, "iterations": 10, "h_steps": {KEY: 2}, "K": {}, "thresholds": {KEY: th}}
    files = {"pilot": pilot, "choice": {KEY: {"decoder": "mlp", "d": 16}}, "gate": {KEY: "pass"}}
    for k, v in files.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
    name = job_name(Cell("S", "A", "MOF-303", "full", 0))
    tc.main(["--cost", name, "--out", str(tmp_path / "out"), "--pilot", str(tmp_path / "pilot.json"),
             "--decoder-choice", str(tmp_path / "choice.json"), "--gate", str(tmp_path / "gate.json")])
    assert job_name(seen["cell"]) == name and seen["gate"] == {KEY: "pass"} and seen["w"] == "/kaggle/input"
