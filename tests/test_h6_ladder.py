"""H6 under the H3a ladder (R6 item 22; R7, author's decision 4): S's search uses its trained cell (no retraining)
and rolls out under the key's fixes (the ladder's h and integrator); U and U+F (not projected) keep the base h."""
from p3b import h6
from p3b.train.cells import job_name


def test_s_search_rolls_out_under_the_ladder_with_its_own_weights():
    pilot = {"h_steps": 2, "kappa": 1.0, "ladder": ["halve h"]}
    cell, lad = h6.search_cell("S", 1, pilot)
    assert job_name(cell) == "p3b-s-a-m303-full-s1" and lad["h_steps"] == 4 and lad["integrator"] == "rk4"


def test_unprojected_arms_keep_the_base_h_and_no_fixes():
    pilot = {"h_steps": 2, "kappa": 1.0, "ladder": ["halve h", "discrete-gradient integrator"]}
    for arm in ("U", "U+F"):
        cell, lad = h6.search_cell(arm, 0, pilot)
        assert lad["h_steps"] == 2 and lad["fixes"] == [] and lad["integrator"] == "rk4"


def test_no_ladder_is_the_base_rollout():
    cell, lad = h6.search_cell("S", 0, {"h_steps": 2, "kappa": 1.0})
    assert lad["h_steps"] == 2 and lad["integrator"] == "rk4"
