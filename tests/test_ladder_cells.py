"""The ladder in the cells (R7, author's decision 4: rollout-only): a projected arm trains at the base h with RK4 and
its trained weights are evaluated under the key's fixes (pilot["ladder"]: the pending fixes on the validation sets,
the final record's on the test sets); every row and every meta (evaluate, floor, cost) carries the applied ladder
config; a validation re-evaluation under fixes writes its own file (<cell>_<set>_x<n>.json)."""
import json

from test_review_fixes_plan4 import QUICK, _cp, study  # noqa: F401  (fixture)

from p3b import ladder
from p3b.records import H3A_LADDER
from p3b.train.cells import Cell

KEY = "A_MOF-303"
ONE = ("halve h",)


def _pilot(**kw):
    return dict(_cp(), lr={"U": 1e-3, "S": 1e-3}, **kw)


def test_a_projected_arm_trains_at_the_base_and_is_evaluated_under_the_fixes(study, tmp_path):  # noqa: F811
    from p3b.train.cells import evaluate_cell, job_name, train_cell
    c = Cell("S", "A", "MOF-303", "full", 0)
    out = train_cell(c, str(study), str(tmp_path), _pilot(), quick=QUICK)
    doc = json.loads(out.read_text())
    base = ladder.config("S", [], _pilot()["h_steps"], _pilot()["kappa"])
    assert out.name == job_name(c) + ".json" and doc["meta"]["ladder"] == base
    want = ladder.config("S", list(ONE), _pilot()["h_steps"], _pilot()["kappa"])
    assert want["h_steps"] == 2 * _pilot()["h_steps"]
    rv = evaluate_cell(c, "validation", str(study), str(tmp_path), _pilot(ladder=list(ONE)), gate={}, quick=QUICK)
    assert rv.name == f"{job_name(c)}_validation_x1.json"                 # the same weights, rolled out with the fix
    assert all(r["ladder"] == want for r in json.loads(rv.read_text())["rows"])
    ev = evaluate_cell(c, "test", str(study), str(tmp_path), _pilot(),
                       gate={KEY: {"record": "pass", "fixes": list(ONE)}}, quick=QUICK)
    e = json.loads(ev.read_text())
    assert e["meta"]["ladder"] == base and all(r["ladder"] == want for r in e["rows"])


def test_u_proj_is_evaluated_under_the_records_fixes_with_us_weights(study, tmp_path):  # noqa: F811
    from p3b.train.cells import evaluate_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0, ("U+proj",))
    train_cell(c, str(study), str(tmp_path), _pilot(), quick=QUICK)
    fixes = list(H3A_LADDER)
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
