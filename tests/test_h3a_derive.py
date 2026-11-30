"""H3a's record derived from the result rows (review M1 (c); PREREG 6 H3a; R7 and the author's decisions on the
adversarial read of R7): every expected full-data projected cell's validation and long-validation rows under the
current fixes are read, pooled per arm and set, and compared with the limits (tests/test_r7_review.py checks the rule
itself). No limit exceeded: "pass"; exceeded with a fix left: "pending" with the next fix appended (the projected arms
are re-evaluated under it with their trained weights); exceeded after the whole ladder: "defect". A hand-entered
record that contradicts the derivation is refused."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from test_r7_review import N, _write

from p3b.records import H3A_LADDER, derive_h3a

ROOT = Path(__file__).resolve().parent.parent
KEY = "A_MOF-303"
ALL = [(s, j) for s in range(5) for j in range(2)]


def _bad(arm, set_name, what="defect", k=N):
    return {(arm, set_name, s, j): {what: k} for s, j in ALL}


def test_no_defect_is_pass(tmp_path):
    _write(tmp_path)
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pass" and rec["fixes"] == []
    assert rec["evidence"]["max_rate"]["defect"] == 0.0 and rec["evidence"]["defect_bound"] == 1e-3


def test_a_defect_with_a_fix_left_is_pending_with_the_next_fix(tmp_path):
    _write(tmp_path, _bad("S-M", "long_validation", k=20))                   # 2e-3 pooled
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pending" and rec["fixes"] == ["halve h"]
    assert rec["evidence"]["worst"]["defect"] == {"arm": "S-M", "set": "long_validation", "rate": pytest.approx(2e-3),
                                                  "intervals": 10 * N}
    assert rec["evidence"]["failed"] == ["defect"]


def test_a_defect_after_the_whole_ladder_is_final(tmp_path):
    _write(tmp_path, _bad("U+proj", "validation"), fixes=H3A_LADDER)
    assert derive_h3a(str(tmp_path), KEY, 1e-3, list(H3A_LADDER))["record"] == "defect"


def test_only_rows_under_the_current_fixes_count(tmp_path):
    _write(tmp_path, _bad("S", "validation"), fixes=())                       # before the fix: a defect
    _write(tmp_path, {}, fixes=("halve h",))                                  # under it: clean
    rec = derive_h3a(str(tmp_path), KEY, 1e-3, ["halve h"])
    assert rec["record"] == "pass" and rec["fixes"] == ["halve h"]
    assert rec["evidence"]["max_rate"] == {"defect": 0.0, "entropy": 0.0, "balance": 0.0}


def test_a_missing_arm_cannot_be_derived(tmp_path):
    _write(tmp_path, skip={("S-L", s) for s in range(5)})
    with pytest.raises(ValueError, match="S-L"):
        derive_h3a(str(tmp_path), KEY, 1e-3, [])


def _cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "records.py"), "h3a", *args],
                          capture_output=True, text=True)


def test_cli_derives_writes_and_refuses_a_contradicting_hand_record(tmp_path):
    res = tmp_path / "res"
    _write(res, _bad("S", "validation"))
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"thresholds": {KEY: {"defect_bound": 1e-3}}}))
    out = tmp_path / "h3a_gate.json"
    bad = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out), "--record", "pass")
    assert bad.returncode != 0 and "contradicts" in bad.stderr and not out.exists()
    ok = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out))
    assert ok.returncode == 0, ok.stderr
    assert json.loads(out.read_text())[KEY]["record"] == "pending"
    assert json.loads(out.read_text())[KEY]["fixes"] == ["halve h"]
    _write(res, {}, fixes=("halve h",))                                       # re-evaluated under the fix: clean
    ok = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out))   # reads the fixes
    assert ok.returncode == 0 and json.loads(out.read_text())[KEY]["record"] == "pass"
    assert json.loads(out.read_text())[KEY]["fixes"] == ["halve h"]
    red = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out), "--reductions", "S-Pi")
    assert red.returncode == 0, red.stderr
