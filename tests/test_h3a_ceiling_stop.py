"""H3a's final records after R7 (author's decision 4): the ladder is rollout-only and cheap, so the ceiling stop of R6
item 29 is gone; a pass reached after fixes ({"record": "pass", "fixes": a ladder prefix}) is final for writer and
analysis, a defect only with the whole ladder."""
import pytest

from p3b.records import H3A_LADDER, h3a_final
from p3b.stats.analysis import _h3a_record


def test_a_pass_after_fixes_is_final_for_both():
    v = {"record": "pass", "fixes": ["halve h"]}
    assert h3a_final({"K": v}, "K")["record"] == "pass"
    assert _h3a_record(v, "K") == ("pass", ["halve h"])


def test_a_defect_stopped_by_the_ceiling_is_no_longer_final():
    v = {"record": "defect", "fixes": ["halve h"], "stopped": "ceiling"}
    with pytest.raises(PermissionError):
        h3a_final({"K": v}, "K")
    with pytest.raises(ValueError):
        _h3a_record(v, "K")


def test_a_defect_with_the_whole_ladder_is_final():
    v = {"record": "defect", "fixes": list(H3A_LADDER)}
    assert h3a_final({"K": v}, "K")["record"] == "defect" and _h3a_record(v, "K") == ("defect", list(H3A_LADDER))


def test_fixes_out_of_order_are_refused():
    v = {"record": "pass", "fixes": ["discrete-gradient integrator"]}
    with pytest.raises(ValueError):
        _h3a_record(v, "K")
    assert tuple(H3A_LADDER)[0] == "halve h"


def test_the_records_cli_has_no_ceiling_option():
    import subprocess
    import sys
    from pathlib import Path
    cli = str(Path(__file__).resolve().parent.parent / "scripts" / "records.py")
    out = subprocess.run([sys.executable, cli, "h3a", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--ceiling-exhausted" not in out.stdout and "--reductions" in out.stdout
