"""Plan 3, Task 7: verdict words, attribution, the coarse-solver statement, consistency, headline."""
import itertools
import math

import pytest

from p3b.stats.words import (LABELS, attribution, coarse_solver_statement, consistency, consistency_h4,
                             directional_word, h4_word, headline)

LOG_M = math.log(1.10)


@pytest.mark.parametrize("a,b,ratio,ci,word", [
    (True, True, 0.70, (0.6, 0.85), "SUPPORTED"),
    (True, True, 0.90, (0.82, 0.97), "SMALL"),
    (False, False, 0.98, (0.85, 1.10), "REFUTED"),
    (False, False, 1.30, (1.10, 1.50), "REFUTED (REVERSED)"),
    (False, True, 0.70, (0.6, 0.85), "INCONCLUSIVE"),
    (False, False, 0.80, (0.60, 1.00), "INCONCLUSIVE"),
])
def test_directional_words(a, b, ratio, ci, word):
    assert directional_word(a, b, ratio, ci) == word


@pytest.mark.parametrize("equiv,ci,demoted,word", [
    (True, (-0.05, 0.05), False, "EQUIVALENT"),
    (False, (LOG_M + 0.01, 0.4), False, "S WORSE"),
    (False, (-0.4, -LOG_M - 0.01), False, "S BETTER"),
    (False, (-0.2, 0.2), False, "INCONCLUSIVE"),
    (True, (-0.05, 0.05), True, "unresolved"),
])
def test_h4_words(equiv, ci, demoted, word):
    assert h4_word(equiv, ci, LOG_M, demoted) == word


def test_attribution():
    assert attribution({"U+F": True, "U+F+proj": True, "S-L": True}, False, False) == \
        ["the constraint", "the constraint in training", "fixed physical potentials"]
    assert attribution({"U+F": False, "U+F+proj": False, "S-L": False}, True, True) == \
        ["the physical information, not the constraint"]
    assert attribution({"U+F": False, "U+F+proj": False, "S-L": False}, True, False) == \
        ["the information suffices; the constraint's added value is unresolved"]
    assert attribution({"U+F": False, "U+F+proj": False, "S-L": False}, False, False) == \
        ["not separable from the information at this power"]


def test_coarse_solver_statement():
    assert coarse_solver_statement(True, False) == "useful against the coarse solver"
    assert coarse_solver_statement(False, True) == \
        "a coarse consistent solver makes the learned model unnecessary for this system"
    assert coarse_solver_statement(False, False) == "unresolved against the coarse solver"
    # R6 item 11 (changed expectation: it raised before R6): the claims are exclusive, "unnecessary" needs S not
    # shown superior to the non-inferior X, so superiority to every X leaves only "useful"
    assert coarse_solver_statement(True, True) == "useful against the coarse solver"


def test_consistency_table():
    assert consistency("SUPPORTED", "SUPPORTED") == "CONSISTENT"
    assert consistency("SUPPORTED", "SMALL") == "PARTLY CONSISTENT"
    assert consistency("SMALL", "REFUTED") == "INCONSISTENT"
    assert consistency("REFUTED", "REFUTED (REVERSED)") == "CONSISTENT"
    assert consistency("INCONCLUSIVE", "INCONCLUSIVE") == "NOT INFORMATIVE"
    assert consistency_h4("EQUIVALENT", "S BETTER") == "PARTLY CONSISTENT"
    assert consistency_h4("S WORSE", "EQUIVALENT") == "INCONSISTENT"
    assert consistency_h4("S WORSE", "S WORSE") == "CONSISTENT"
    assert consistency_h4("INCONCLUSIVE", "S WORSE") == "NOT INFORMATIVE"
    # R6 item 18: NOT TESTABLE counts as INCONCLUSIVE in Section 7 (it gave INCONSISTENT before)
    for w in ("EQUIVALENT", "S BETTER", "S WORSE", "NOT TESTABLE"):
        assert consistency_h4("NOT TESTABLE", w) == "NOT INFORMATIVE"
        assert consistency_h4(w, "NOT TESTABLE") == "NOT INFORMATIVE"
        assert consistency("NOT TESTABLE", "SUPPORTED") == "NOT INFORMATIVE"


def test_h3b_word():
    """R6 item 7: SUPPORTED if p <= 0.05 and rho >= 0.3; SMALL if p <= 0.05 and rho < 0.3; REFUTED if the
    90 % interval lies entirely below 0.3; INCONCLUSIVE otherwise."""
    from p3b.stats.words import h3b_word
    assert h3b_word(0.01, 0.5, (0.35, 0.7)) == "SUPPORTED"
    assert h3b_word(0.05, 0.3, (0.1, 0.5)) == "SUPPORTED"
    assert h3b_word(0.01, 0.2, (0.05, 0.35)) == "SMALL"
    assert h3b_word(0.4, 0.0, (-0.2, 0.25)) == "REFUTED"
    assert h3b_word(0.2, 0.1, (-0.2, 0.4)) == "INCONCLUSIVE"
    # review M4: SUPPORTED and SMALL also need (b), the 90 % interval's lower bound above 0
    assert h3b_word(0.01, 0.4, (-0.05, 0.6)) == "INCONCLUSIVE"
    assert h3b_word(0.01, 0.2, (0.0, 0.35)) == "INCONCLUSIVE"


def _compose(carrying, h1, h2, cons, row="2"):
    from p3b.stats.words import compose_headline
    return compose_headline(row, carrying, h1, h2, [], cons, "unresolved against the coarse solver", "S BETTER", 1.10)


def test_compose_headline_demotes_per_hypothesis():
    """Review minor 7: a SUPPORTED carrying hypothesis keeps "pays" unless it is INCONSISTENT on the second
    isotherm or on system B; a demoted one "helps in one setting" and is named with where it holds."""
    both = {"H1": ("CONSISTENT", "CONSISTENT"), "H2": ("CONSISTENT", "INCONSISTENT")}
    t = _compose(["H1", "H2"], "SUPPORTED", "SUPPORTED", both)
    assert t.startswith("Structure pays in long-horizon stability; helps in one setting in data efficiency "
                        "(data efficiency holds in system A (MOF-303), the second isotherm).")
    alld = {"H1": ("INCONSISTENT", "CONSISTENT"), "H2": ("CONSISTENT", "INCONSISTENT")}
    t = _compose(["H1", "H2"], "SUPPORTED", "SUPPORTED", alld)
    assert t.startswith("Structure helps in one setting in long-horizon stability and data efficiency (stability "
                        "holds in system A (MOF-303), system B; data efficiency holds in system A (MOF-303), the "
                        "second isotherm).")
    keep = {"H1": ("CONSISTENT", "PARTLY CONSISTENT"), "H2": ("NOT INFORMATIVE", "CONSISTENT")}
    assert _compose(["H1", "H2"], "SUPPORTED", "SUPPORTED", keep).startswith(
        "Structure pays in long-horizon stability and data efficiency.")
    t = _compose(["H1"], "SUPPORTED", "REFUTED (REVERSED)", {"H1": ("INCONSISTENT", "INCONSISTENT")}, row="3")
    assert t.startswith("Structure helps in one setting in long-horizon stability (stability holds in system A "
                        "(MOF-303)), at a price in short-horizon accuracy + no data efficiency (REVERSED).")


def test_compose_headline_without_qualifiers():
    """R6 item 15: the replication's and B's rows are reported without qualifiers."""
    from p3b.stats.words import compose_headline
    text = compose_headline("2", ["H1"], "SUPPORTED", "SMALL", ["the constraint"], {"H1": ("CONSISTENT", "CONSISTENT")},
                            "useful against the coarse solver", "S BETTER", 1.10, qualifiers=False)
    assert text == "Structure pays in long-horizon stability."


V = ["SUPPORTED", "SMALL", "REFUTED", "INCONCLUSIVE"]
H4 = ["EQUIVALENT", "S BETTER", "S WORSE", "unresolved"]


def test_headline_partitions_all_256_cases_and_matches_the_prereg_labels():
    seen = set()
    for g, h1, h2, h4, h3a in itertools.product([False, True], V, V, H4, ["pass", "defect"]):
        row, text = headline(g, h1, h2, h4, h3a)
        seen.add(row)
        if g:
            assert row == "1"
        if row in ("8a", "10a"):
            assert h1 == h2 == "REFUTED" and h3a == "pass"
        if row in ("2", "3", "4", "5", "6", "7"):
            assert {"SUPPORTED", "SMALL"} & {h1, h2}
    assert seen == set(LABELS)


def test_reversed_counts_as_refuted_in_the_headline():
    assert headline(False, "REFUTED (REVERSED)", "REFUTED", "EQUIVALENT", "pass")[0] == "8a"
