"""The H3a fix ladder as configuration (review M1; PREREG 6, H3a, lines 429-435): each fix, applied cumulatively in
ladder order to every projected arm (S, S-M, S-Pi, S-L, U+proj, U+F+proj) in training and evaluation:
"halve h" = twice the RK4 steps per snapshot interval, "discrete-gradient integrator" = p3b.latent.discrete_gradient,
"kappa x 10" = the projection's kappa times 10. S, S-M, S-Pi and S-L train through their projected step, so a fix
changes their training: they are retrained under it (their cells carry the ladder and get their own job names);
U+proj and U+F+proj own no parameters and are re-evaluated under it with U's and U+F's weights."""
import json

import pytest

from p3b import ladder
from p3b.records import H3A_LADDER
from p3b.train.cells import Cell, cells, job_name


def test_config_applies_the_fixes_cumulatively_to_projected_arms_only():
    base = ladder.config("S", [], h_steps=2, kappa=1e-3)
    assert base == {"fixes": [], "h_steps": 2, "integrator": "rk4", "kappa": 1e-3}
    assert ladder.config("S", ["halve h"], 2, 1e-3) == {"fixes": ["halve h"], "h_steps": 4, "integrator": "rk4",
                                                        "kappa": 1e-3}
    full = ladder.config("U+proj", list(H3A_LADDER), 2, 1e-3)
    assert full == {"fixes": list(H3A_LADDER), "h_steps": 4, "integrator": "discrete-gradient",
                    "kappa": pytest.approx(1e-2)}
    for arm in ("U", "U+F", "P", "FNO", "U-long"):                   # not projected: never changed
        assert ladder.config(arm, list(H3A_LADDER), 2, 1e-3) == base
    with pytest.raises(ValueError, match="order"):
        ladder.config("S", ["kappa x 10"], 2, 1e-3)


def test_the_projected_and_retrained_arms():
    assert ladder.PROJECTED_ARMS == ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")
    assert ladder.RETRAINED == ("S", "S-M", "S-Pi", "S-L")


def test_cells_under_a_ladder_carry_it_and_get_their_own_job_names():
    key_fixes = {"A_MOF-303": ["halve h"]}
    cs = cells(ladder=key_fixes)
    s = next(c for c in cs if c.arm == "S" and (c.system, c.material, c.size, c.seed) == ("A", "MOF-303", "full", 0))
    u = next(c for c in cs if c.arm == "U" and (c.system, c.material, c.size, c.seed) == ("A", "MOF-303", "full", 0))
    b = next(c for c in cs if c.arm == "S" and c.system == "B" and c.size == "full" and c.seed == 0)
    assert s.ladder == ("halve h",)
    assert job_name(s) == job_name(Cell("S", "A", "MOF-303", "full", 0)) + "-x1"
    assert u.ladder == () and job_name(u) == "p3b-u-a-m303-full-s0"              # U is never retrained
    assert b.ladder == () and len(cs) == len(cells())


def test_ladder_from_the_h3a_gate_file(tmp_path):
    p = tmp_path / "h3a_gate.json"
    p.write_text(json.dumps({"A_MOF-303": {"record": "pending", "fixes": ["halve h"]}, "B": "pass",
                             "A_Al-fumarate": {"record": "pass", "fixes": []}}))
    assert ladder.from_gate(str(p)) == {"A_MOF-303": ["halve h"], "B": [], "A_Al-fumarate": []}
    assert ladder.from_gate(str(tmp_path / "missing.json")) == {}
