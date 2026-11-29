"""R6 item 6 (PREREG 6, Analysis specification): the test sets open after H3a's FINAL record, "pass" or "defect"
(a defect only once every fix of the ladder has been applied; the record lists the fixes applied), never while a
fix is pending. p3b.records defines the record; cells.evaluate_cell and cells.floor_cell use it."""
import json

import pytest

from test_review_fixes_plan4 import QUICK, _cp, study  # noqa: F401  (fixture)

from p3b.records import H3A_LADDER, h3a_final, write_h3a_gate

KEY = "A_MOF-303"
DEFECT = {"record": "defect", "fixes": list(H3A_LADDER)}


def test_the_ladder_is_the_registered_one_in_order():
    assert H3A_LADDER == ("halve h", "discrete-gradient integrator", "kappa x 10")


@pytest.mark.parametrize("value", ["pass", {"record": "pass", "fixes": []},
                                   {"record": "pass", "fixes": ["halve h"]},
                                   {"record": "pass", "fixes": list(H3A_LADDER)}, DEFECT])
def test_final_records_open_the_test_sets(value):
    rec = h3a_final({KEY: value}, KEY)
    assert rec["record"] in ("pass", "defect")
    assert rec["fixes"] == ([] if isinstance(value, str) else value["fixes"])       # bare "pass": no fix


@pytest.mark.parametrize("value, why", [
    (None, "no H3a record"),
    ("pending", "not final"),
    ("defect", "whole ladder"),                               # review M2: a bare defect lists no fixes
    ({"record": "pending", "fixes": ["halve h"]}, "not final"),
    ({"record": "defect", "fixes": ["halve h"]}, "pending"),  # fixes 2 and 3 still to apply
    ({"record": "defect", "fixes": ["kappa x 10", "halve h", "discrete-gradient integrator"]}, "order"),
    ({"record": "pass", "fixes": ["kappa x 10"]}, "order"),
    ({"record": "pass", "fixes": ["lr / 2"]}, "order"),
])
def test_anything_else_keeps_them_closed(value, why):
    gate = {} if value is None else {KEY: value}
    with pytest.raises(PermissionError, match=why):
        h3a_final(gate, KEY)


def test_writer_validates_and_round_trips(tmp_path):
    p = tmp_path / "h3a_gate.json"
    write_h3a_gate(p, {KEY: DEFECT, "B": {"record": "pass", "fixes": []}})
    doc = json.loads(p.read_text())
    assert doc == {KEY: DEFECT, "B": {"record": "pass", "fixes": []}}
    with pytest.raises(PermissionError):
        write_h3a_gate(tmp_path / "bad.json", {KEY: {"record": "defect", "fixes": []}})
    with pytest.raises(PermissionError, match="whole ladder"):
        write_h3a_gate(tmp_path / "bare.json", {KEY: "defect"})
    write_h3a_gate(tmp_path / "pass.json", {KEY: "pass"})                  # a bare "pass" is kept as is
    assert json.loads((tmp_path / "pass.json").read_text()) == {KEY: "pass"}
    assert not (tmp_path / "bad.json").exists()


def test_evaluate_cell_opens_on_a_final_defect_and_refuses_a_pending_one(study, tmp_path):  # noqa: F811
    from p3b.train.cells import Cell, evaluate_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0)
    train_cell(c, str(study), str(tmp_path), _cp(), quick=QUICK)
    for bad in ({}, {KEY: "pending"}, {KEY: {"record": "defect", "fixes": ["halve h"]}}):
        with pytest.raises(PermissionError, match="H3a"):
            evaluate_cell(c, "test", str(study), str(tmp_path), _cp(), gate=bad, quick=QUICK)
    out = evaluate_cell(c, "test", str(study), str(tmp_path), _cp(), gate={KEY: DEFECT}, quick=QUICK)
    doc = json.loads(out.read_text())
    assert {r["set"] for r in doc["rows"]} == {"test"}
    assert doc["meta"]["h3a"] == DEFECT                         # the record the set was opened under
    with pytest.raises(PermissionError, match="whole ladder"):
        evaluate_cell(c, "test", str(study), str(tmp_path), _cp(), gate={KEY: "defect"}, quick=QUICK)


def test_floor_cell_uses_the_same_rule(study, tmp_path):  # noqa: F811
    from p3b.train.cells import Cell, floor_cell
    c = Cell("S", "A", "MOF-303", "full", 0)
    with pytest.raises(PermissionError, match="H3a"):
        floor_cell(c, "test", str(study), str(tmp_path), _cp(), {KEY: {"record": "pending", "fixes": []}},
                   quick=QUICK)


def test_records_cli_h3a_adds_a_key_and_refuses_a_pending_defect(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    cli = str(Path(__file__).resolve().parent.parent / "scripts" / "records.py")
    out = tmp_path / "h3a_gate.json"
    subprocess.run([sys.executable, cli, "h3a", "--out", str(out), "--key", "B", "--record", "pass"], check=True)
    subprocess.run([sys.executable, cli, "h3a", "--out", str(out), "--key", KEY, "--record", "defect", "--fixes",
                    *H3A_LADDER], check=True)
    assert json.loads(out.read_text()) == {"B": {"record": "pass", "fixes": []}, KEY: DEFECT}
    bad = subprocess.run([sys.executable, cli, "h3a", "--out", str(out), "--key", "B", "--record", "defect",
                          "--fixes", "halve h"], capture_output=True, text=True)
    assert bad.returncode != 0 and "pending" in bad.stderr
    assert json.loads(out.read_text())["B"] == {"record": "pass", "fixes": []}     # unchanged


def test_records_cli_merges_cost_and_decoder_files(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    cli = str(Path(__file__).resolve().parent.parent / "scripts" / "records.py")
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"key": KEY, "arm": "S", "cost": {"S": {"throughput": 3.0, "latency": 0.5}}}))
    g = {"field_nrmse": 0.01, "field_nrmse_per_field": [0.01], "field_nrmse_channels": 0.01, "outlet_c": 0.01,
         "outlet_T": 0.01, "balance_N": 0.001, "balance_E": 0.001, "passed": True}
    d = tmp_path / "d.json"
    d.write_text(json.dumps({"key": KEY, "seed": 0, "gate": g}))
    subprocess.run([sys.executable, cli, "cost", "--out", str(tmp_path / "cost.json"), str(c)], check=True)
    subprocess.run([sys.executable, cli, "decoder-ood", "--out", str(tmp_path / "dg.json"), str(d)], check=True)
    assert json.loads((tmp_path / "cost.json").read_text()) == {KEY: {"S": 3.0}}
    assert json.loads((tmp_path / "cost_latency.json").read_text()) == {KEY: {"S": 0.5}}
    assert json.loads((tmp_path / "dg.json").read_text()) == {KEY: [g]}
