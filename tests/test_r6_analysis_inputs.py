"""p3b/stats/analysis.py reads the records exactly as the pipeline writes them (R6 items 14, 19-21): contingency.json
from p3b.records (steps as integers, with halvings and a note beside them), h6_regret.json from p3b.h6 (null regrets ->
NOT TESTABLE), U's balance_drift_50 from the result rows; and its notes no longer call those writers missing."""
import json

from p3b import records
from p3b.stats import analysis


def _data(files):
    return analysis._Data({"rows": {}, "floors": {}, "files": files}, {})


def test_no_stale_notes_about_missing_writers_or_the_h3a_gate():
    assert "No writer exists" not in analysis.__doc__
    assert not any(n.startswith("Item 6") for n in analysis.OPEN)
    assert not any("no row carries" in n for n in analysis.OPEN)       # RH_step is in the rows (item 21)


def test_contingency_as_written_by_records(tmp_path):
    p = tmp_path / "contingency.json"
    records.write_contingency(p, [1, 2], halvings=1, note="pilot timing")
    d = _data({"contingency.json": json.loads(p.read_text())})
    assert d.steps == [1, 2] and d.missing == []
    records.write_contingency(p)
    assert _data({"contingency.json": json.loads(p.read_text())}).steps == []


def test_h6_regret_as_written_by_h6_null_is_not_testable(tmp_path):
    from p3b import h6
    recs = []
    for i in range(8):
        reg = {a: {str(s): 0.1 + 0.01 * i for s in range(h6.H6_SEEDS[a])} for a in h6.H6_ARMS}
        recs.append({"index": i, "point": {}, "regret": reg, "best": {}, "benchmark": None, "optima": {}})
    recs[3]["regret"]["U"]["2"] = None
    path = h6.write_regret(str(tmp_path / "h6_regret.json"), recs)
    with open(path) as f:
        doc = json.load(f)
    r = analysis._h6(_data({"h6_regret.json": doc}), 200)
    assert r["word"] == "NOT TESTABLE"
    assert r["null_regrets"] == [{"arm": "U", "seed": 2, "scenario": 3}]
