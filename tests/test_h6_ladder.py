"""H6 under the H3a ladder (R6 item 22): S's search uses the cell trained under the key's fixes and rolls out at the
ladder's h; U and U+F (not retrained, not projected) keep the base h and no fixes."""
from p3b import h6


def test_s_search_cell_carries_the_ladder_and_its_h():
    pilot = {"h_steps": 2, "kappa": 1.0, "ladder": ["halve h"]}
    cell, h = h6.search_cell("S", 1, pilot)
    assert cell.ladder == ("halve h",) and h == 4


def test_unprojected_arms_keep_the_base_h_and_no_fixes():
    pilot = {"h_steps": 2, "kappa": 1.0, "ladder": ["halve h", "discrete-gradient integrator"]}
    for arm in ("U", "U+F"):
        cell, h = h6.search_cell(arm, 0, pilot)
        assert cell.ladder == () and h == 2


def test_no_ladder_is_the_base_cell():
    cell, h = h6.search_cell("S", 0, {"h_steps": 2, "kappa": 1.0})
    assert cell.ladder == () and h == 2
