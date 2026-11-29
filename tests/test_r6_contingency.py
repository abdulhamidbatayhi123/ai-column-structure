"""R6 item 14: contingency.json records which data-cost contingency steps of PREREG Section 2 were applied:
{"steps": [int, ...]} (default {"steps": []}; p3b/stats/analysis.py reads the steps as integers and checks the stored
cycles against them), with "N_z" after step 1 and an optional note."""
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
    assert contingency_record([1, 2, 3, 4], N_z=512, note="pilot timing 2.6 x budget") == {
        "steps": [1, 2, 3, 4], "N_z": 512, "note": "pilot timing 2.6 x budget"}


@pytest.mark.parametrize("steps, nz, why", [([2], None, "order"), ([1, 3], 1024, "order"), ([5], None, "order"),
                                            ([1], None, "N_z"), ([1], 128, "N_z"), ([], 1024, "N_z")])
def test_steps_are_applied_in_order_and_step_1_names_its_grid(steps, nz, why):
    with pytest.raises(ValueError, match=why):
        contingency_record(steps, N_z=nz)


def test_writer_and_cli(tmp_path):
    p = tmp_path / "contingency.json"
    write_contingency(p)
    assert json.loads(p.read_text()) == {"steps": []}
    q = tmp_path / "c2.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "records.py"), "contingency", "--out", str(q),
                    "--steps", "1", "2", "--nz", "1024"], check=True)
    doc = json.loads(q.read_text())
    assert doc == {"steps": [1, 2], "N_z": 1024}
