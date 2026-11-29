"""R6 item 14: contingency.json records which data-cost contingency steps of PREREG Section 2 were applied (default:
none), with the values each step sets, so the analysis can check the stored cycles against it."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from p3b.records import contingency_record, write_contingency

ROOT = Path(__file__).resolve().parent.parent


def test_default_is_no_step_and_the_design_values():
    assert contingency_record() == {"steps_applied": [], "N_z": None, "long_test_cycles": 60, "h1_cycle": 50,
                                    "long_validation_cycles": [40, 60], "train_pool": 256,
                                    "replication_long_test": 48, "note": ""}


def test_each_step_sets_its_values():
    r = contingency_record([1, 2, 3, 4], N_z=512, note="pilot timing 2.6 x budget")
    assert r["steps_applied"] == [1, 2, 3, 4] and r["N_z"] == 512
    assert r["long_test_cycles"] == 40 and r["h1_cycle"] == 30 and r["long_validation_cycles"] == [20, 40]
    assert r["train_pool"] == 192 and r["replication_long_test"] == 24
    assert r["note"] == "pilot timing 2.6 x budget"


@pytest.mark.parametrize("steps, nz, why", [([2], None, "order"), ([1, 3], 1024, "order"), ([5], None, "order"),
                                            ([1], None, "N_z"), ([1], 128, "N_z"), ([], 1024, "N_z")])
def test_steps_are_applied_in_order_and_step_1_names_its_grid(steps, nz, why):
    with pytest.raises(ValueError, match=why):
        contingency_record(steps, N_z=nz)


def test_writer_and_cli(tmp_path):
    p = tmp_path / "contingency.json"
    write_contingency(p)
    assert json.loads(p.read_text())["steps_applied"] == []
    q = tmp_path / "c2.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "records.py"), "contingency", "--out", str(q),
                    "--steps", "1", "2", "--nz", "1024"], check=True)
    doc = json.loads(q.read_text())
    assert doc["steps_applied"] == [1, 2] and doc["N_z"] == 1024 and doc["h1_cycle"] == 30
