"""H3a's record derived from the flags (review M1 (c); PREREG 6 H3a, lines 429-435; PREREG 10 thresholds, lines
675-677: the projection-defect bound is 10 x the pilot's 99.9th percentile of defect intervals per snapshot interval,
capped at 1e-3; "an interval counts once if any defect flag is set in it"). Every projected arm's validation and
long-validation rows under the current fixes are read; a row whose defect intervals per snapshot interval
(flags.any_defect / n_intervals) exceed the key's defect bound is a defect. No defect: "pass"; a defect with a fix
left: "pending" with the next fix appended (the queue retrains the projected arms under it); a defect after the
whole ladder: "defect". A hand-entered record that contradicts the derivation is refused."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from p3b.records import H3A_LADDER, derive_h3a, expected_projected_arms

ROOT = Path(__file__).resolve().parent.parent
KEY = "A_MOF-303"


def _write(d: Path, rates: dict, fixes=(), n_int=1000):
    """One training results file per projected arm of A-primary (full data, seed 0), its validation rows with the
    given defect rate (default 0)."""
    d.mkdir(parents=True, exist_ok=True)
    for arm in expected_projected_arms(KEY):
        base = {"U+proj": "U", "U+F+proj": "U+F"}.get(arm, arm)
        rows = []
        for set_name in ("validation", "long_validation"):
            for j in range(2):
                k = int(round(rates.get((arm, set_name, j), 0.0) * n_int))
                rows.append({"arm": arm, "set": set_name, "seed": 0, "trajectory": j, "flags": {"any_defect": k},
                             "n_intervals": n_int, "ladder": {"fixes": list(fixes)},
                             "violations": {"N": 0, "E": 0, "S": 0}, "balance_violation_intervals": 0,
                             "failed_cycle": None})
        meta = {"arm": base, "system": "A", "material": "MOF-303", "size": "full", "seed": 0}
        (d / f"{base}_{arm.replace('+', 'p')}_{len(fixes)}.json").write_text(json.dumps({"meta": meta, "rows": rows}))


def test_the_projected_arms_of_each_key():
    assert expected_projected_arms(KEY) == ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")
    assert expected_projected_arms("B") == ("S", "S-L", "U+F+proj")
    assert expected_projected_arms("A_Al-fumarate") == ("S", "U+F+proj")


def test_no_defect_is_pass(tmp_path):
    _write(tmp_path, {})
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pass" and rec["fixes"] == []
    assert rec["evidence"]["max_share"]["defect"] == 0.0 and rec["evidence"]["defect_bound"] == 1e-3


def test_a_defect_with_a_fix_left_is_pending_with_the_next_fix(tmp_path):
    _write(tmp_path, {("S-M", "long_validation", 1): 0.002})
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pending" and rec["fixes"] == ["halve h"]
    assert rec["evidence"]["worst"]["defect"] == {"arm": "S-M", "set": "long_validation", "seed": 0,
                                                  "trajectory": 1, "share": 0.002}
    assert rec["evidence"]["failed"] == ["defect"]


def test_a_defect_after_the_whole_ladder_is_final(tmp_path):
    _write(tmp_path, {("U+proj", "validation", 0): 0.01}, fixes=H3A_LADDER)
    assert derive_h3a(str(tmp_path), KEY, 1e-3, list(H3A_LADDER))["record"] == "defect"


def test_only_rows_under_the_current_fixes_count(tmp_path):
    _write(tmp_path, {("S", "validation", 0): 0.5}, fixes=())               # before the fix: a defect
    _write(tmp_path, {}, fixes=("halve h",))                               # under it: clean
    rec = derive_h3a(str(tmp_path), KEY, 1e-3, ["halve h"])
    assert rec["record"] == "pass" and rec["fixes"] == ["halve h"] and rec["evidence"]["n_rows"] == 24
    assert rec["evidence"]["max_share"] == {"defect": 0.0, "entropy": 0.0, "balance": 0.0}


def test_a_missing_arm_cannot_be_derived(tmp_path):
    _write(tmp_path, {})
    next(tmp_path.glob("S-L_*.json")).unlink()
    with pytest.raises(ValueError, match="S-L"):
        derive_h3a(str(tmp_path), KEY, 1e-3, [])


def _cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "records.py"), "h3a", *args],
                          capture_output=True, text=True)


def test_cli_derives_writes_and_refuses_a_contradicting_hand_record(tmp_path):
    res = tmp_path / "res"
    _write(res, {("S", "validation", 0): 0.01})
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"thresholds": {KEY: {"defect_bound": 1e-3}}}))
    out = tmp_path / "h3a_gate.json"
    bad = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out), "--record", "pass")
    assert bad.returncode != 0 and "contradicts" in bad.stderr and not out.exists()
    ok = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out))
    assert ok.returncode == 0, ok.stderr
    assert json.loads(out.read_text())[KEY]["record"] == "pending"
    assert json.loads(out.read_text())[KEY]["fixes"] == ["halve h"]
    _write(res, {}, fixes=("halve h",))                                     # retrained under the fix: clean
    ok = _cli("--derive", str(res), "--pilot", str(pilot), "--key", KEY, "--out", str(out))   # reads the fixes
    assert ok.returncode == 0 and json.loads(out.read_text())[KEY]["record"] == "pass"
    assert json.loads(out.read_text())[KEY]["fixes"] == ["halve h"]
