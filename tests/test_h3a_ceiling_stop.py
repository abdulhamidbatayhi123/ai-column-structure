"""R6 item 29: the H3a ladder's retraining is paid from the ceiling through the reduction order; if a fix still does
not fit, the ladder stops and the record is a final defect with the fixes applied so far and stopped = "ceiling".
Also: a pass reached after fixes ({"record": "pass", "fixes": a ladder prefix}) is final for writer and analysis."""
import pytest

from p3b.records import H3A_LADDER, h3a_final
from p3b.stats.analysis import _h3a_record


def test_a_pass_after_fixes_is_final_for_both():
    v = {"record": "pass", "fixes": ["halve h"]}
    assert h3a_final({"K": v}, "K") ["record"] == "pass"
    assert _h3a_record(v, "K") == ("pass", ["halve h"])


def test_a_defect_stopped_by_the_ceiling_is_final_for_both():
    v = {"record": "defect", "fixes": ["halve h"], "stopped": "ceiling"}
    assert h3a_final({"K": v}, "K")["record"] == "defect"
    assert _h3a_record(v, "K") == ("defect", ["halve h"])


def test_a_partial_defect_without_the_ceiling_stop_is_not_final():
    v = {"record": "defect", "fixes": ["halve h"]}
    with pytest.raises(PermissionError):
        h3a_final({"K": v}, "K")
    with pytest.raises(ValueError):
        _h3a_record(v, "K")


def test_fixes_out_of_order_are_refused():
    v = {"record": "pass", "fixes": ["kappa x 10"]}
    with pytest.raises(ValueError):
        _h3a_record(v, "K")
    assert tuple(H3A_LADDER)[0] == "halve h"
