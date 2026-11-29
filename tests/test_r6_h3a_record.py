"""R6 item 6 (PREREG 6, Analysis specification): the test sets open after H3a's FINAL record, "pass" or "defect"
(a defect only once every fix of the ladder has been applied; the record lists the fixes applied), never while a
fix is pending. p3b.records defines the record; cells.evaluate_cell and cells.floor_cell use it."""
import json

import pytest

from test_review_fixes_plan4 import QUICK, _cp, study  # noqa: F401  (fixture)

from p3b.records import H3A_LADDER, h3a_final, write_h3a_gate

KEY = "A_MOF-303"
DEFECT = {"record": "defect", "fixes_applied": list(H3A_LADDER)}


def test_the_ladder_is_the_registered_one_in_order():
    assert H3A_LADDER == ("halve h", "discrete-gradient integrator", "kappa x 10")


@pytest.mark.parametrize("value", ["pass", {"record": "pass", "fixes_applied": []},
                                   {"record": "pass", "fixes_applied": ["halve h"]},
                                   {"record": "pass", "fixes_applied": list(H3A_LADDER)}, DEFECT])
def test_final_records_open_the_test_sets(value):
    rec = h3a_final({KEY: value}, KEY)
    assert rec["record"] in ("pass", "defect") and isinstance(rec["fixes_applied"], list)


@pytest.mark.parametrize("value, why", [
    (None, "no H3a record"),
    ("pending", "not final"),
    ({"record": "pending", "fixes_applied": ["halve h"]}, "not final"),
    ("defect", "fixes"),                                              # a defect must list the fixes applied
    ({"record": "defect", "fixes_applied": ["halve h"]}, "pending"),  # fixes 2 and 3 still to apply
    ({"record": "defect", "fixes_applied": ["kappa x 10", "halve h", "discrete-gradient integrator"]}, "order"),
    ({"record": "pass", "fixes_applied": ["kappa x 10"]}, "order"),
    ({"record": "pass", "fixes_applied": ["lr / 2"]}, "order"),
])
def test_anything_else_keeps_them_closed(value, why):
    gate = {} if value is None else {KEY: value}
    with pytest.raises(PermissionError, match=why):
        h3a_final(gate, KEY)


def test_writer_validates_and_round_trips(tmp_path):
    p = tmp_path / "h3a_gate.json"
    write_h3a_gate(p, {KEY: DEFECT, "B": {"record": "pass", "fixes_applied": []}})
    doc = json.loads(p.read_text())
    assert doc == {KEY: DEFECT, "B": {"record": "pass", "fixes_applied": []}}
    with pytest.raises(PermissionError):
        write_h3a_gate(tmp_path / "bad.json", {KEY: {"record": "defect", "fixes_applied": []}})
    assert not (tmp_path / "bad.json").exists()


def test_evaluate_cell_opens_on_a_final_defect_and_refuses_a_pending_one(study, tmp_path):  # noqa: F811
    from p3b.train.cells import Cell, evaluate_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0)
    train_cell(c, str(study), str(tmp_path), _cp(), quick=QUICK)
    for bad in ({}, {KEY: "pending"}, {KEY: {"record": "defect", "fixes_applied": ["halve h"]}}):
        with pytest.raises(PermissionError, match="H3a"):
            evaluate_cell(c, "test", str(study), str(tmp_path), _cp(), gate=bad, quick=QUICK)
    out = evaluate_cell(c, "test", str(study), str(tmp_path), _cp(), gate={KEY: DEFECT}, quick=QUICK)
    doc = json.loads(out.read_text())
    assert {r["set"] for r in doc["rows"]} == {"test"}
    assert doc["meta"]["h3a"] == DEFECT                         # the record the set was opened under


def test_floor_cell_uses_the_same_rule(study, tmp_path):  # noqa: F811
    from p3b.train.cells import Cell, floor_cell
    c = Cell("S", "A", "MOF-303", "full", 0)
    with pytest.raises(PermissionError, match="H3a"):
        floor_cell(c, "test", str(study), str(tmp_path), _cp(), {KEY: {"record": "pending", "fixes_applied": []}},
                   quick=QUICK)
