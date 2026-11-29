"""The ladder in the cells (review M1 (a), (b)): a retrained arm trains and evaluates under its cell's fixes (h_steps
doubled, the discrete-gradient integrator, kappa x 10), U+proj and U+F+proj are evaluated under the H3a record's
fixes with U's weights; every row and every meta (evaluate, floor, cost) carries the applied ladder config, and a test
set is refused when the H3a record's fixes differ from those the cell was trained with."""
import json

import pytest

from test_review_fixes_plan4 import QUICK, _cp, study  # noqa: F401  (fixture)

from p3b import ladder
from p3b.records import H3A_LADDER
from p3b.train.cells import Cell

KEY = "A_MOF-303"
ONE = ("halve h",)


def _pilot():
    return dict(_cp(), lr={"U": 1e-3, "S": 1e-3})


def test_a_retrained_arm_trains_and_evaluates_under_its_ladder(study, tmp_path):  # noqa: F811
    from p3b.train.cells import evaluate_cell, job_name, train_cell
    c = Cell("S", "A", "MOF-303", "full", 0, ladder=ONE)
    out = train_cell(c, str(study), str(tmp_path), _pilot(), quick=QUICK)
    doc = json.loads(out.read_text())
    want = ladder.config("S", list(ONE), _pilot()["h_steps"], _pilot()["kappa"])
    assert out.name == job_name(c) + ".json" and job_name(c).endswith("-x1")
    assert doc["meta"]["ladder"] == want and want["h_steps"] == 2 * _pilot()["h_steps"]
    assert all(r["ladder"] == want and r["n_intervals"] > 0 for r in doc["rows"])
    with pytest.raises(PermissionError, match="ladder"):                 # the record lists other fixes
        evaluate_cell(c, "test", str(study), str(tmp_path), _pilot(), gate={KEY: "pass"}, quick=QUICK)
    ev = evaluate_cell(c, "test", str(study), str(tmp_path), _pilot(),
                       gate={KEY: {"record": "pass", "fixes": list(ONE)}}, quick=QUICK)
    e = json.loads(ev.read_text())
    assert e["meta"]["ladder"] == want and all(r["ladder"] == want for r in e["rows"])


def test_u_proj_is_evaluated_under_the_records_fixes_with_us_weights(study, tmp_path):  # noqa: F811
    from p3b.train.cells import evaluate_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0, ("U+proj",))
    train_cell(c, str(study), str(tmp_path), _pilot(), quick=QUICK)
    fixes = list(H3A_LADDER[:2])
    ev = evaluate_cell(c, "test", str(study), str(tmp_path), _pilot(), gate={KEY: {"record": "pass", "fixes": fixes}},
                       quick=QUICK)
    rows = json.loads(ev.read_text())["rows"]
    u = [r for r in rows if r["arm"] == "U"]
    up = [r for r in rows if r["arm"] == "U+proj"]
    assert u and up
    assert all(r["ladder"] == ladder.config("U", fixes, 1, 1e-3) and r["ladder"]["fixes"] == [] for r in u)
    want = ladder.config("U+proj", fixes, 1, 1e-3)
    assert want["integrator"] == "discrete-gradient" and want["h_steps"] == 2
    assert all(r["ladder"] == want for r in up)
    assert all("dg_unconverged" in r["flags"] or r["failed_cycle"] is not None for r in up)


def test_floor_and_cost_record_the_ladder(study, tmp_path):  # noqa: F811
    import shutil
    from p3b.train.cells import cost_cell, floor_cell, train_cell
    d = tmp_path / "data"
    shutil.copytree(study / "train", d / "train")
    shutil.copytree(study / "test", d / "long_test")
    inp = tmp_path / "inp"
    c = Cell("U", "A", "MOF-303", "full", 0, ("U+proj",))
    train_cell(c, str(d), str(inp / "k"), _pilot(), quick=QUICK)
    gate = {KEY: {"record": "pass", "fixes": list(ONE)}}
    fl = floor_cell(Cell("S", "A", "MOF-303", "full", 0), "long_test", str(d), str(tmp_path / "f"),
                    dict(_pilot(), ae_input_root=str(inp)), gate, quick=QUICK)
    meta = json.loads(fl.read_text())["meta"]
    assert meta["ladder"] == ladder.config("U+proj", list(ONE), 1, 1e-3)
    co = cost_cell(c, str(d), str(inp / "k"), _pilot(), gate, quick=QUICK)
    cm = json.loads(co.read_text())
    assert cm["ladder"] == {"U": ladder.config("U", list(ONE), 1, 1e-3),
                            "U+proj": ladder.config("U+proj", list(ONE), 1, 1e-3)}
