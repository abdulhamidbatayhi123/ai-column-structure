"""R8 (freeze_decisions 1f part 2, captain rulings of 2026-12-07 rule 5 and A2): the phase-1 learning-rate rule for runs
that fail, arm-uniform. A rate is admissible only if its run skipped at most 5 % of its iterations and no validation
rollout failed (its loss is then finite; already coded). Among admissible rates: the smallest loss, ties to the smaller
rate (unchanged). No admissible rate: the arm takes the smallest rate of the grid (3e-4), is listed as "lr_failed", and
the pilot continues instead of stopping. An lr_failed arm takes no part in phase 2's iteration rule."""
import json

import pytest

from p3b.pilot import collect, rules
from p3b.pilot.pieces import LR_ARMS, _tag
from test_pilot_collect import KEY, _w

NAN = float("nan")


def test_the_fallback_is_the_smallest_rate_of_the_grid():
    assert rules.LR_FALLBACK == min(rules.LR_GRID) == 3e-4


def test_an_arm_with_no_admissible_rate_takes_the_fallback_and_is_listed():
    lr, failed = rules.lr_with_fallback({"U": {3e-4: 2.0, 1e-3: 1.0, 3e-3: NAN}, "X": {3e-4: NAN, 1e-3: NAN, 3e-3: NAN}})
    assert lr == {"U": 1e-3, "X": 3e-4} and failed == ["X"]


def test_the_fallback_uses_no_loss_and_no_count():
    """Whatever non-finite values the rates carry (NaN or inf), the fallback is the same."""
    a, _ = rules.lr_with_fallback({"X": {3e-4: NAN, 1e-3: float("inf"), 3e-3: NAN}})
    b, _ = rules.lr_with_fallback({"X": {3e-4: float("inf"), 1e-3: NAN, 3e-3: float("-inf")}})
    assert a == b == {"X": 3e-4}


def test_iterations_are_chosen_without_the_lr_failed_arms():
    curves = {"U": [(1000, 1.0), (2000, 0.5), (3000, 0.495)], "X": [(1000, NAN), (2000, NAN), (3000, NAN)]}
    assert rules.choose_iterations(curves) is None                         # the registered rule alone stops
    assert rules.choose_iterations_excluding(curves, ["X"]) == 3000


def test_stage1_continues_with_an_lr_failed_arm(tmp_path):
    s0 = {"d": {KEY: 24}}
    bad = LR_ARMS[-1]
    for a in LR_ARMS:
        _w(tmp_path, f"lr_{_tag(a)}.json",
           {"0.0003": NAN, "0.001": NAN, "0.003": NAN} if a == bad else {"0.0003": 2.0, "0.001": 1.0, "0.003": NAN}, s0)
    s = collect.stage(1, tmp_path, s0, keys=(KEY,))
    assert s["lr"][bad] == 3e-4 and s["lr_failed"] == [bad]
    assert all(v == 1e-3 for a, v in s["lr"].items() if a != bad)
    for a in LR_ARMS:
        _w(tmp_path, f"curve_{_tag(a)}.json",
           [[1000, NAN], [2000, NAN], [3000, NAN]] if a == bad else [[1000, 1.0], [2000, 0.5], [3000, 0.495]], s)
    s = collect.stage(2, tmp_path, s, keys=(KEY,))
    assert s["iterations"] == 3000 and s["lr_failed"] == [bad]


def test_without_a_failed_arm_the_stage_is_as_before(tmp_path):
    s0 = {"d": {KEY: 24}}
    for a in LR_ARMS:
        _w(tmp_path, f"lr_{_tag(a)}.json", {"0.0003": 2.0, "0.001": 1.0, "0.003": NAN}, s0)
    s = collect.stage(1, tmp_path, s0, keys=(KEY,))
    assert "lr_failed" not in s and all(v == 1e-3 for v in s["lr"].values())


def test_a_non_failed_arm_whose_curve_turns_nan_still_stops_the_pilot(tmp_path):
    """Registered behaviour kept for every arm that is not lr_failed (the rule changes nothing else)."""
    s = {"d": {KEY: 24}, "lr": {a: 1e-3 for a in LR_ARMS}}
    for a in LR_ARMS:
        _w(tmp_path, f"curve_{_tag(a)}.json", [[1000, 1.0], [2000, NAN], [3000, NAN]], s)
    with pytest.raises(RuntimeError, match="pilot stops"):
        collect.stage(2, tmp_path, s, keys=(KEY,))


def test_collect_ae_copies_each_autoencoders_provenance_json_beside_it(tmp_path):
    """Review of r8-t13 (2026-12-07), finding 8: the T13 provenance (weight-hash trace, CPU record) travels with the
    autoencoder into results/pilot_ae and the kit; a stale provenance file without its autoencoder is removed."""
    src = tmp_path / "pieces" / "kernel-a"
    src.mkdir(parents=True)
    (src / "ae_A_MOF-303_pilot_s0.pt").write_bytes(b"w")
    (src / "ae_A_MOF-303_pilot_s0.json").write_text('{"value": {"params_sha256_trace": []}}')
    dst = tmp_path / "ae"
    dst.mkdir()
    (dst / "ae_B_None_pilot_s0.json").write_text("{}")                    # stale
    got = collect.collect_ae(tmp_path / "pieces", dst)
    assert [p.name for p in got] == ["ae_A_MOF-303_pilot_s0.pt"]
    assert (dst / "ae_A_MOF-303_pilot_s0.json").read_text() == '{"value": {"params_sha256_trace": []}}'
    assert not (dst / "ae_B_None_pilot_s0.json").exists()
