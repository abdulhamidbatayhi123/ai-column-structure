"""R6 item 14: contingency.json records which data-cost contingency steps of PREREG Section 2 were applied:
{"steps": [int, ...]} (default {"steps": []}; p3b/stats/analysis.py reads the steps as integers and checks the stored
cycles against them), with "halvings" (1 or 2) after step 1 and an optional note. The study's fine grid per system
is the design's (A 2048, B 1024; results/timing_reference.json data_cost_decision) halved that many times
(p3b.records.study_nz), read by the grid-convergence criterion and the H6 reference job (review minor 3)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from p3b.records import contingency_record, write_contingency

ROOT = Path(__file__).resolve().parent.parent


def test_default_is_no_step():
    assert contingency_record() == {"steps": []}


def test_steps_with_the_grid_and_a_note():
    assert contingency_record([1, 2, 3, 4], halvings=2, note="pilot timing 2.6 x budget") == {
        "steps": [1, 2, 3, 4], "halvings": 2, "note": "pilot timing 2.6 x budget"}


def test_study_nz_halves_the_design_grid():
    from p3b.records import study_nz
    assert study_nz(None, "A") == 2048 and study_nz(None, "B") == 1024 and study_nz({"steps": []}, "A") == 2048
    assert study_nz(contingency_record([1], halvings=1), "A") == 1024
    assert study_nz(contingency_record([1, 2], halvings=2), "B") == 256


# [2] alone is valid since step 1 may apply zero times (tests/test_contingency_skip_step1.py); [3] is not
@pytest.mark.parametrize("steps, nz, why", [([3], None, "order"), ([1, 3], 1, "order"), ([5], None, "order"),
                                            ([1], None, "halvings"), ([1], 3, "halvings"), ([], 1, "halvings")])
def test_steps_are_applied_in_order_and_step_1_names_its_halvings(steps, nz, why):
    with pytest.raises(ValueError, match=why):
        contingency_record(steps, halvings=nz)


def test_writer_and_cli(tmp_path):
    p = tmp_path / "contingency.json"
    write_contingency(p)
    assert json.loads(p.read_text()) == {"steps": []}
    q = tmp_path / "c2.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "records.py"), "contingency", "--out", str(q),
                    "--steps", "1", "2", "--halvings", "1"], check=True)
    doc = json.loads(q.read_text())
    assert doc == {"steps": [1, 2], "halvings": 1}
