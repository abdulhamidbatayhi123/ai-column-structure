"""PREREG 2: step 1 (halve N_z) applies zero times when grid convergence fails at N_z/2; the later steps then
apply in order from step 2. Such a decision must be recordable."""
import pytest

from p3b.records import contingency_record


def test_steps_from_2_without_halving_are_recordable():
    assert contingency_record([2, 3])["steps"] == [2, 3]


def test_out_of_order_or_gapped_steps_are_refused():
    for bad in ([3], [1, 3], [2, 4], [2, 1]):
        with pytest.raises(ValueError):
            contingency_record(bad, halvings=1 if 1 in bad else None)
