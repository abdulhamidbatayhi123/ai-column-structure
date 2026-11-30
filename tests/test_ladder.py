"""The H3a fix ladder as configuration (PREREG 6, H3a; R7, author's decision 4): each fix, applied cumulatively in
ladder order to every projected arm (S, S-M, S-Pi, S-L, U+proj, U+F+proj) AT ROLLOUT ONLY: "halve h" = twice the RK4
steps per snapshot interval, "discrete-gradient integrator" = p3b.latent.discrete_gradient. kappa x 10 is dropped (it
raises the kappa_binds rate and the residual deficit by construction). No arm is retrained: the trained weights are
re-evaluated under the fixes, so cells carry no ladder and keep their job names."""
import json

import pytest

from p3b import ladder
from p3b.records import H3A_LADDER
from p3b.train.cells import cells, job_name


def test_config_applies_the_fixes_cumulatively_to_projected_arms_only():
    base = ladder.config("S", [], h_steps=2, kappa=1e-3)
    assert base == {"fixes": [], "h_steps": 2, "integrator": "rk4", "kappa": 1e-3}
    assert ladder.config("S", ["halve h"], 2, 1e-3) == {"fixes": ["halve h"], "h_steps": 4, "integrator": "rk4",
                                                        "kappa": 1e-3}
    full = ladder.config("U+proj", list(H3A_LADDER), 2, 1e-3)
    assert full == {"fixes": list(H3A_LADDER), "h_steps": 4, "integrator": "discrete-gradient", "kappa": 1e-3}
    for arm in ("U", "U+F", "P", "FNO", "U-long"):                   # not projected: never changed
        assert ladder.config(arm, list(H3A_LADDER), 2, 1e-3) == base
    with pytest.raises(ValueError, match="order"):
        ladder.config("S", ["discrete-gradient integrator"], 2, 1e-3)
    with pytest.raises(ValueError, match="order"):
        ladder.config("S", ["halve h", "discrete-gradient integrator", "kappa x 10"], 2, 1e-3)


def test_the_projected_arms():
    assert ladder.PROJECTED_ARMS == ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")


def test_cells_carry_no_ladder_and_keep_their_job_names():
    names = [job_name(c) for c in cells()]
    assert not any("-x" in n for n in names) and "p3b-s-a-m303-full-s0" in names


def test_ladder_from_the_h3a_gate_file(tmp_path):
    p = tmp_path / "h3a_gate.json"
    p.write_text(json.dumps({"A_MOF-303": {"record": "pending", "fixes": ["halve h"]}, "B": "pass",
                             "A_Al-fumarate": {"record": "pass", "fixes": []}}))
    assert ladder.from_gate(str(p)) == {"A_MOF-303": ["halve h"], "B": [], "A_Al-fumarate": []}
    assert ladder.from_gate(str(tmp_path / "missing.json")) == {}
