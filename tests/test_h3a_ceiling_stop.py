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


def test_derive_stops_the_ladder_at_the_ceiling(tmp_path, monkeypatch):
    from p3b import records
    import json
    monkeypatch.setattr(records, "expected_projected_arms", lambda key: ["S"])
    row = {"arm": "S", "set": "validation", "seed": 0, "trajectory": 0, "n_intervals": 100,
           "flags": {"any_defect": 50}, "ladder": {"fixes": []},
           "violations": {"N": 0, "E": 0, "S": 0}, "balance_violation_intervals": 0, "failed_cycle": None}
    (tmp_path / "c.json").write_text(json.dumps({"meta": {"system": "A", "material": "MOF-303"}, "rows": [row]}))
    assert records.derive_h3a(str(tmp_path), "A_MOF-303", 0.01, [])["record"] == "pending"
    d = records.derive_h3a(str(tmp_path), "A_MOF-303", 0.01, [], ceiling_ok=False)
    assert d["record"] == "defect" and d["fixes"] == [] and d["stopped"] == "ceiling"
    assert records.h3a_final({"A_MOF-303": d}, "A_MOF-303")["record"] == "defect"
