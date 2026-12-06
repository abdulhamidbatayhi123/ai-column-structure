"""scripts/budget.py prices h PER KEY (AgentHub ruling 2026-12-04, R8 item 4): the pilot chooses h per key (PREREG 10;
pilot stage "h_steps" is {key: steps}), so jobs(), need() and ladder_reevaluation() take h as an int (every key) or a
dict {key: steps}, and each cell's training, evaluation, floor, cost, H6 (A-primary) and ladder costs use its key's h.
The int behaviour is unchanged. The h = 4 training cost of the structured arms takes the measured h4/h2 ratio of S
(results/r8_diag/out/train_diag.json) where it is materially above the linear model's."""
import pytest

from test_budget import ARMS, budget, flat_inputs

P, R, B = budget.P_KEY, budget.R_KEY, budget.B_KEY


def sloped_inputs():
    """h matters: every arm 1 s per iteration at h = 1, 2 s at h = 2; batched steps 0.1 s and 0.2 s per interval."""
    t = flat_inputs()
    t["train"] = {f"{a}|h{k}|t1": {"wall_s_per_iteration": float(k)} for a in ARMS for k in (1, 2)}
    t["step_S"] = {f"h{k}|b48": {"wall_s_per_interval": 0.1 * k} for k in (1, 2)}
    return t


def _strip(js):
    return [(j["kind"], j["stage"], round(j["hours"], 9), tuple(sorted(j["blocks"]))) for j in js]


def test_a_dict_with_one_h_for_every_key_prices_as_the_int():
    t = sloped_inputs()
    for h in (2, 4):
        hd = {P: h, R: h, B: h}
        a, b = budget.need(t, 3600, h, 4, 13), budget.need(t, 3600, hd, 4, 13)
        assert set(a["blocks"]) == set(b["blocks"])
        assert all(a["blocks"][k]["hours"] == pytest.approx(b["blocks"][k]["hours"]) for k in a["blocks"])
        assert a["packed"] == pytest.approx(b["packed"]) and a["single"] == pytest.approx(b["single"])
        la, lb = a["ladder_reevaluation"], b["ladder_reevaluation"]
        assert la["session_hours"] == pytest.approx(lb["session_hours"]) and la["test_sets"] == pytest.approx(lb["test_sets"])
        assert _strip(budget.jobs(t, budget.design_cells(), 3600, h, 4)) == _strip(budget.jobs(t, budget.design_cells(), 3600, hd, 4))


def test_every_job_of_a_key_is_priced_at_that_keys_h():
    t = sloped_inputs()
    cs = budget.design_cells()
    mixed = budget.jobs(t, cs, 3600, {P: 4, R: 2, B: 2}, 4)
    at = {h: budget.jobs(t, cs, 3600, h, 4) for h in (2, 4)}
    for key, h in ((P, 4), (R, 2), (B, 2)):
        pick = lambda js: [j for j in js if j.get("key") == key and j["kind"] in ("training", "evaluation", "cost")]  # noqa: E731
        assert pick(mixed) and _strip(pick(mixed)) == _strip(pick(at[h]))
    for kind in ("floor", "H6"):                          # A-primary only: A_MOF-303's h
        pick = lambda js: [j for j in js if j["kind"] == kind]  # noqa: E731
        assert _strip(pick(mixed)) == _strip(pick(at[4]))


def test_a_mixed_h_lies_between_all_keys_at_2_and_all_at_4():
    t = sloped_inputs()
    tot = lambda h: budget.need(t, 3600, h, 4, 13)  # noqa: E731
    lo, mid, mid2, hi = tot(2), tot({P: 4, R: 2, B: 2}), tot({P: 4, R: 4, B: 2}), tot(4)
    for f in (lambda n: n["blocks"]["training, latent arms"]["hours"], lambda n: n["packed"]["session_hours"],
              lambda n: n["ladder_reevaluation"]["session_hours"]):
        assert f(lo) < f(mid) < f(mid2) < f(hi)


def test_the_ladder_prices_each_cell_at_its_keys_h():
    t = sloped_inputs()
    cs = budget.design_cells()
    lo, hi = budget.ladder_reevaluation(t, cs, 2), budget.ladder_reevaluation(t, cs, 4)
    only_b = budget.ladder_reevaluation(t, [c for c in cs if c["key"] == B], {P: 4, R: 4, B: 2})
    assert only_b["test_sets"] == pytest.approx(budget.ladder_reevaluation(t, [c for c in cs if c["key"] == B], 2)["test_sets"])
    mixed = budget.ladder_reevaluation(t, cs, {P: 4, R: 2, B: 2})
    assert lo["levels"][1] < mixed["levels"][1] < hi["levels"][1]


def test_a_missing_key_in_the_h_dict_is_an_error():
    with pytest.raises(KeyError):
        budget.need(sloped_inputs(), 3600, {P: 4, R: 2}, 4, 13)


def test_the_measured_h4_ratio_prices_the_structured_arms_training_at_h4():
    t = sloped_inputs()
    t["h4_over_h2"] = {"ratio": 2.5, "source": "test"}
    for arm in ("S", "S-L", "S-M", "S-Pi"):
        assert budget._s_per_iteration(t, arm, 4) == pytest.approx(2.0 * 2.5)
        assert budget._s_per_iteration(t, arm, 2) == pytest.approx(2.0)             # h = 2 is measured: unchanged
    for arm in ("U", "U+F", "P", "FNO"):
        assert budget._s_per_iteration(t, arm, 4) == pytest.approx(4.0)              # linear, as before
    assert budget.run_hours(t, "U-long", 3600, 4) == budget.run_hours(t, "S", 3600, 4)  # U-long trains for S's time


def test_the_measured_ratio_comes_from_the_r8_diagnostic():
    m = budget.measured_h4_ratio(str(budget.ROOT) + "/results")
    assert m["minutes"] == {"S@h2": 100.3, "S@h4": 250.2}
    assert m["ratio"] == pytest.approx(250.2 / 100.3)
    assert budget.measured_h4_ratio("/nonexistent") is None


def test_the_ratio_is_used_only_when_materially_above_the_linear_models():
    train = {"S|h1|t1": {"wall_s_per_iteration": 1.0}, "S|h2|t1": {"wall_s_per_iteration": 2.0}}   # model 4/2 = 2
    assert budget.h4_multiplier(train, {"ratio": 2.5}) == pytest.approx(2.5)
    assert budget.h4_multiplier(train, {"ratio": 2.05}) is None                   # within 10 % of the model
    assert budget.h4_multiplier(train, None) is None


def test_the_printed_scenarios(capsys, monkeypatch):
    t = sloped_inputs()
    t["sources"] = {"train": "x"}
    monkeypatch.setattr(budget, "load_inputs", lambda r: t)
    monkeypatch.setattr(budget, "conv_factor", lambda r: None)
    budget.main(["--iterations", "3600"])
    out = capsys.readouterr().out
    assert [s[0] for s in budget.SCENARIOS] == ["all keys at 2", "all keys at 4", "A_MOF-303 at 4, others at 2",
                                                "A_MOF-303 and A_Al-fumarate at 4, B at 2"]
    rows = [l for l in out.splitlines() if l.startswith("  scenario ")]
    assert len(rows) == 8                                 # 4 scenarios x K = 4, 1
    assert "freeze limit 1,170" in out and "ceiling 1,300" in out
