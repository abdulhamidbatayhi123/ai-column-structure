"""The adversarial review of R6 (author's decisions M2-M7 and minors 1, 2, 4, 6, 8), on in-memory result rows in the
format p3b.eval.evaluate writes (p3b.stats.analysis._Data), so each rule is checked without a full synthetic world."""
import math

import numpy as np
import pytest

from p3b.stats import analysis as A

KEY, REPL = "A_MOF-303", "A_Al-fumarate"
LADDER = ["halve h", "discrete-gradient integrator"]                    # rollout-only (R7, decision 4)
GATES = {"decoder_choice.json": {k: {"decoder": "mlp", "d": 32} for k in A.KEYS},
         "reference_gate.json": {k: "pass" for k in A.KEYS}, "h3a_gate.json": {k: "pass" for k in A.KEYS},
         "contingency.json": {"steps": []}}


def _rows(err, n_cyc=60, extra=None):
    """{seed: {t: row}} with a constant error err[t, s] over n_cyc cycles."""
    out = {}
    for s in range(err.shape[1]):
        out[s] = {}
        for t in range(err.shape[0]):
            r = {"arm": "?", "trajectory": t, "seed": s, "design_index": t, "e": [float(err[t, s])] * n_cyc,
                 "eps": [float(err[t, s])] * n_cyc}
            if extra:
                r.update(extra(t, s))
            out[s][t] = r
    return out


def _data(rows, expected, files=None):
    return A._Data({"rows": rows, "floors": {}, "files": dict(GATES, **(files or {}))}, expected)


# ---- M2: the H3a record --------------------------------------------------------------------------------
def test_h3a_record_only_bare_pass_or_a_full_defect_ladder():
    assert A._h3a_record("pass", KEY) == ("pass", [])
    assert A._h3a_record({"record": "defect", "fixes": LADDER}, KEY) == ("defect", LADDER)
    # R6 item 29: a pass dict (after fixes, or none) is final, as in p3b.records.h3a_final
    assert A._h3a_record({"record": "pass", "fixes": []}, KEY) == ("pass", [])
    for bad in ("defect", {"record": "defect", "fixes": LADDER[:1]},
                {"record": "defect", "fixes": LADDER[:1], "stopped": "ceiling"},
                {"record": "defect"}, None, "PASS"):
        with pytest.raises(ValueError):
            A._h3a_record(bad, KEY)


# ---- M3 and M4: H3b ------------------------------------------------------------------------------------
def _h3b_data(drift_fn, n_s=5):
    rng = np.random.default_rng(1)
    err = 0.02 * np.exp(0.5 * rng.standard_normal((48, 1))) * np.ones((1, n_s))
    err[0, 0] = 0.5                                                     # trajectory 0, seed 0 failed: capped
    rows = {(KEY, "full", "U", "long_test"): _rows(err, extra=lambda t, s: drift_fn(t, s, err))}
    return _data(rows, {(KEY, "full", "U"): list(range(n_s))})


def test_h3b_failed_trajectory_gets_infinite_drift():
    d = _h3b_data(lambda t, s, err: {"balance_drift_50": None if (t, s) == (0, 0) else float(err[t, s])})
    h = A._h3b(d, KEY, 200)
    assert h["word"] == "SUPPORTED" and h["n_traj"] == 48 and h["n_infinite_drift"] == 1
    assert h["ci"][0] > 0 and h["rho"] > 0.9


def test_h3b_not_testable_only_when_the_field_is_absent():
    d = _h3b_data(lambda t, s, err: {})
    assert A._h3b(d, KEY, 200)["word"] == "NOT TESTABLE"


# ---- M5 and minor 1: the coarse-solver statement -------------------------------------------------------
def _coarse_data(c_factor, cost=None):
    rng = np.random.default_rng(2)
    base = 0.02 * np.exp(0.3 * rng.standard_normal((48, 1)))
    s_err = base * np.exp(0.01 * rng.standard_normal((48, 5)))
    rows = {(KEY, "full", "S", "long_test"): _rows(s_err)}
    exp = {(KEY, "full", "S"): list(range(5))}
    for c in A.C_GRIDS:
        rows[(KEY, "full", c, "long_test")] = _rows(base * c_factor)
        exp[(KEY, "full", c)] = [0]
    return _data(rows, exp, {"cost.json": cost} if cost else None)


def test_coarse_superiority_uses_the_registered_margin():
    same = {KEY: {"S": 10.0, **{c: 10.0 for c in A.C_GRIDS}}}
    near = A._coarse(_coarse_data(1.05, same), KEY, 200)          # S 5 % better: not superior by 10 %
    assert near["superior_to_all"] is False and near["noninferior_any"] is True
    assert near["statement"] == "a coarse consistent solver makes the learned model unnecessary for this system"
    far = A._coarse(_coarse_data(1.25, same), KEY, 200)           # S 20 % better: superior beyond log 1.10
    assert far["superior_to_all"] is True and far["statement"] == "useful against the coarse solver"
    assert far["margin"] == pytest.approx(1.10)


def test_missing_cost_json_is_listed():
    d = _coarse_data(1.25)
    assert A._coarse(d, KEY, 200)["statement"] == "unresolved against the coarse solver"
    assert {"file": "cost.json"} in d.missing


# ---- minor 2: the competence gate checks the expected seeds and trajectories -----------------------------
def _val(n_traj=32, seeds=(0, 1, 2, 3, 4)):
    err = np.full((n_traj, len(seeds)), 0.03)
    r = _rows(err, n_cyc=6)
    return {s: r[i] for i, s in enumerate(seeds)}


def test_competence_gate_not_computable_when_cells_are_missing():
    exp = {(KEY, "full", "U"): [0, 1, 2, 3, 4], (KEY, "full", "S"): [0, 1, 2, 3, 4]}
    ok = _data({(KEY, "full", "U", "validation"): _val(), (KEY, "full", "S", "validation"): _val()}, exp)
    assert A._gates(ok, KEY)["competence"]["outcome"] == "pass"
    short = _data({(KEY, "full", "U", "validation"): _val(),
                   (KEY, "full", "S", "validation"): _val(seeds=(0, 1, 2, 3))}, exp)
    g = A._gates(short, KEY)
    assert g["failed"] and g["competence"]["outcome"].startswith("competence gate not computable")
    assert {"key": KEY, "arm": "S", "size": "full", "set": "validation", "missing_seeds": [4]} in short.missing
    few = _data({(KEY, "full", "U", "validation"): _val(n_traj=31), (KEY, "full", "S", "validation"): _val()}, exp)
    assert A._gates(few, KEY)["competence"]["outcome"].startswith("competence gate not computable")


# ---- minor 4: a 24-trajectory replication long test needs contingency step 4 -----------------------------
def test_replication_cut_without_step_4_is_not_testable():
    rows = {(REPL, "full", "S", "long_test"): _rows(np.full((24, 3), 0.02))}
    exp = {(REPL, "full", "S"): [0, 1, 2]}
    d = _data(rows, exp)                                               # contingency.json: no steps
    with pytest.raises(A.NotTestable):
        d.matrix(REPL, "S", "H1")
    assert any("step" in e and "24" in e for e in d.errors)
    d4 = _data(rows, exp, {"contingency.json": {"steps": [4]}})
    seeds, m, _ = d4.matrix(REPL, "S", "H1")
    assert m.shape == (24, 3) and d4.errors == []


# ---- minor 6: TOST guards ------------------------------------------------------------------------------------
def test_tost_with_one_trajectory_is_not_testable():
    with pytest.raises(A.NotTestable):
        A._tost(np.array([0.01]), math.log(1.10), 0.05)
    assert A._tost(np.full(5, 0.0), math.log(1.10), 0.05)["equivalent"] is True


# ---- M7: H6 regret of an arm with no finite design ---------------------------------------------------------
def test_h6_null_regret_from_no_finite_design_is_one():
    reg = {"U": {str(s): [0.2] * 8 for s in range(5)}, "S": {str(s): [0.0] * 8 for s in range(5)}}
    reg["U"]["1"][4] = None
    scen = [{"index": i, "optima": {"U": {"1": {"design": None, "no_finite_design": True}}} if i == 4 else {},
             "missing": []} for i in range(8)]
    r = A._h6(_data({}, {}, {"h6_regret.json": {"regret": reg, "scenarios": scen}}), 200)
    assert r["word"] != "NOT TESTABLE" and r["no_finite_design"] == [{"arm": "U", "seed": 1, "scenario": 4}]
    scen[4] = {"index": 4, "optima": {"U": {"1": {"design": {"alpha": 1.0}}}}, "missing": []}   # a failed reference
    r = A._h6(_data({}, {}, {"h6_regret.json": {"regret": reg, "scenarios": scen}}), 200)
    assert r["word"] == "NOT TESTABLE" and r["null_regrets"] == [{"arm": "U", "seed": 1, "scenario": 4}]


# ---- minor 8 ---------------------------------------------------------------------------------------------
def test_docstring_names_items_1_to_21():
    assert "items 1 to 18" not in A.__doc__ and "items 1 to 21" in A.__doc__
