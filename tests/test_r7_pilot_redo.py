"""Author's decisions of 2026-11-30 on the pilot (items B and C):

B. A pilot trajectory whose rollout failed at the chosen h counts with defect share 1 in the percentile of the
   defect bound (so the bound becomes the cap 1e-3 once failures reach the 99.9th percentile); it never blocks the
   pilot (collect.final).
C. The redo at h = 4 is a deterministic revision: PILOT_H_STEPS is a function of PILOT_REVISION through a table
   ({"r5": 2, "r5-h4": 4}); the R5 redo error tells the operator to set PILOT_REVISION = "r5-h4", which changes
   every stage hash, and rerun phases 1 to 3; under the redo revision no further redo is asked.
"""
import json
import math

import pytest

from p3b.pilot import collect, pieces, rules, runs
from p3b.pilot.pieces import LR_ARMS, PRIMARY_KEY, restrict, stage_sha

KEY = PRIMARY_KEY


# ---- B -----------------------------------------------------------------------------------------------------------
def test_a_failed_pilot_rollout_has_defect_share_1():
    from types import SimpleNamespace
    assert runs.defect_share(SimpleNamespace(failed_cycle=3, flags={"any_defect": 2}), 100) == 1.0
    assert runs.defect_share(SimpleNamespace(failed_cycle=None, flags={"any_defect": 2}), 100) == 0.02
    assert runs.defect_share(SimpleNamespace(failed_cycle=None, flags={}), 100) == 0.0


def test_the_defect_bound_reads_a_failed_trajectory_as_share_1_and_caps():
    th = rules.thresholds({"N": 1e-7}, [1e-4, -1e-6], [1.0], [0.0] * 99 + [float("nan")], 1e-3, 0.0)
    assert th["defect_bound"] == rules.DEFECT_CAP
    th = rules.thresholds({"N": 1e-7}, [1e-4, -1e-6], [1.0], [0.0] * 100, 1e-3, 0.0)
    assert th["defect_bound"] == 1e-4                                       # the floor (author's decision 2)


def test_final_does_not_stop_on_a_failed_rollout_and_writes_share_1(tmp_path):
    from test_review_fixes_plan5 import _STAT, _full_stage, _write_all
    stage = _full_stage()
    _write_all(tmp_path, stage)
    p = tmp_path / f"s_{KEY}.json"
    piece = json.loads(p.read_text())
    piece["value"]["defects_per_step"]["2"] = [0.0, float("nan")]          # an old piece: NaN for a failure
    p.write_text(json.dumps(piece))
    collect.final(tmp_path, tmp_path / "inputs", stage, keys=(KEY,), hyp_stat=_STAT, draws=50)
    th = json.loads((tmp_path / "inputs" / "threshold_inputs.json").read_text())
    assert th[KEY]["defects_per_step"] == [0.0, 1.0]


# ---- C -----------------------------------------------------------------------------------------------------------
def test_the_provisional_h_is_a_function_of_the_revision():
    assert pieces.PILOT_H_BY_REVISION == {"r5": 2, "r5-h4": 4, "r8-h4": 4}          # r8-h4: R8 (test_r8_revision)
    assert pieces.PILOT_H_STEPS == pieces.PILOT_H_BY_REVISION[pieces.PILOT_REVISION]
    assert pieces.pilot_h_steps("r5") == 2 and pieces.pilot_h_steps("r5-h4") == 4


def _s_piece(d, stage, rates):
    from p3b.eval.rollout import DEFECT_FLAGS
    pieces._write(d, f"s_{KEY}.json", {"h_check": {k: {"viol_rate": v, "stiff_ok": True, "h_rho": 1.0}
                                                   for k, v in rates.items()},
                                       "g2": [1.0], "defects_per_step": {"2": [0.0], "4": [0.0]},
                                       "defect_flags": list(DEFECT_FLAGS)}, stage=stage)


S3 = {"d": {KEY: 24}, "lr": {a: 1e-3 for a in LR_ARMS}, "iterations": 3000}


def test_the_redo_error_names_the_revision_to_set(tmp_path, monkeypatch):
    _as_revision(monkeypatch, "r5")                                       # a revision at the provisional h = 2
    _s_piece(tmp_path, S3, {"2": 1.0, "4": 0.0})
    with pytest.raises(RuntimeError) as e:
        collect.stage(3, tmp_path, S3, keys=(KEY,))
    assert f'PILOT_REVISION = "{pieces.REDO_REVISION}"' in str(e.value) and "phases 1 to 3" in str(e.value)


def _as_revision(monkeypatch, rev):
    monkeypatch.setattr(pieces, "PILOT_REVISION", rev)
    monkeypatch.setattr(pieces, "PILOT_H_STEPS", pieces.pilot_h_steps(rev))
    monkeypatch.setattr(collect, "PILOT_REVISION", rev)


def test_under_the_redo_revision_the_stage_hashes_change_and_no_further_redo(tmp_path, monkeypatch):
    _as_revision(monkeypatch, "r5")
    before = [stage_sha(restrict(S3, n)) for n in range(4)]
    _as_revision(monkeypatch, pieces.REDO_REVISION)
    after = [stage_sha(restrict(S3, n)) for n in range(4)]
    assert before[0] == after[0]                                            # phase 0 is kept (decision 7)
    assert all(a != b for a, b in zip(before[1:], after[1:]))             # every later stage changes
    _s_piece(tmp_path, S3, {"2": 1.0, "4": 0.0})
    s = collect.stage(3, tmp_path, S3, keys=(KEY,))
    assert s["h_steps"] == {KEY: 4} and s["_revision"] == pieces.REDO_REVISION
    t2 = tmp_path / "two"
    t2.mkdir()
    _s_piece(t2, S3, {"2": 0.0, "4": 0.0})                                # 2 passes after the redo at 4
    s = collect.stage(3, t2, S3, keys=(KEY,))
    assert s["h_steps"] == {KEY: 2}                                         # chosen, no second redo (listed)
    assert math.isfinite(s["h_steps"][KEY])
