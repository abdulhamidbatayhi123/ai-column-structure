"""R6 items 7 and 13: every per-cell result row carries RH_ads and RH_step (system A: the trajectory's design point
and its isotherm's step RH at T_ads; None for B)
and balance_drift_50: the arm's water-balance residual (B: energy) summed over the steps of cycle 50 and normalised
by that cycle's feed water (B: the Section 5 energy normaliser), with balance_drift_cycle saying which cycle was used
(the H1 cycle, 30, when contingency step 2 cut the long test to 40 cycles; None when neither is stored)."""
import json
import shutil

import pytest
import torch

from test_review_fixes_plan4 import POINT_A, QUICK, _cp, study  # noqa: F401  (fixture)

from p3b.eval import evaluate as ev
from p3b.eval.violations import cycle_drift, drift_cycle

KEY = "A_MOF-303"


def test_step_rh_is_the_fits_step_at_its_reference_temperature_and_rises_with_t():
    import json as _json
    from p3b.materials import FIT_PATH, step_rh
    with open(FIT_PATH) as f:
        fits = _json.load(f)
    for m in ("MOF-303", "Al-fumarate"):
        assert step_rh(m, 303.15) == pytest.approx(fits[m]["a2_step_RH"], rel=1e-12)
        assert step_rh(m, 293.15) < step_rh(m, 303.15) < step_rh(m, 313.15)


def test_drift_cycle_is_50_or_the_h1_cycle_of_the_contingency():
    assert drift_cycle(60) == 50 and drift_cycle(50) == 50
    assert drift_cycle(40) == 30                    # PREREG 2, contingency step 2: H1 at cycle 30
    assert drift_cycle(6) is None and drift_cycle(30) is None


def test_cycle_drift_sums_the_cycles_intervals_and_normalises():
    ns = 4
    r = torch.arange(12, dtype=torch.float64)       # 3 cycles x 4 intervals
    assert cycle_drift(r, 2.0, ns, 2) == pytest.approx((4 + 5 + 6 + 7) / 2.0)
    mixed = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float64)
    assert cycle_drift(mixed, 2.0, ns, 1) == pytest.approx(10 / 2.0)                    # R6 item 21: |r| summed
    assert cycle_drift(mixed, 2.0, ns, 1, absolute=False) == pytest.approx(-2 / 2.0)    # the signed sum
    assert cycle_drift(r[:11], 2.0, ns, 3) is None  # the cycle's last interval is missing
    bad = r.clone()
    bad[5] = float("nan")
    assert cycle_drift(bad, 2.0, ns, 2) is None     # a failed step inside the cycle
    assert cycle_drift(None, 2.0, ns, 1) is None and cycle_drift(r, 2.0, ns, None) is None


class _DS:
    def __init__(self, system, n_cycles=60, ns=4):
        self.system = system
        self.X = torch.zeros(1, n_cycles, ns, 3)


def test_row_drift_uses_water_for_a_and_energy_for_b(monkeypatch):
    ns = 4
    res = {"N": torch.ones(60 * ns, dtype=torch.float64), "E": 2 * torch.ones(60 * ns, dtype=torch.float64)}
    norm = {"feed_water": torch.full((1, 60), 8.0, dtype=torch.float64),
            "energy_scale": torch.full((1, 60), 16.0, dtype=torch.float64)}
    res["N"][49 * ns] = -1.0                                         # one negative step in cycle 50
    v, s, c = ev.row_drift(res, {"feed_water": norm["feed_water"], "energy_scale": norm["energy_scale"]},
                           0, ns, _DS("A"), 60)
    assert (v, s, c) == (pytest.approx(4 / 8.0), pytest.approx(2 / 8.0), 50)
    v, s, c = ev.row_drift({"E": res["E"]}, {"energy_scale": norm["energy_scale"]}, 0, ns, _DS("B"), 60)
    assert (v, s, c) == (pytest.approx(8 / 16.0), pytest.approx(8 / 16.0), 50)
    assert ev.row_drift({"E": res["E"]}, norm, 0, ns, _DS("B"), 6) == (None, None, None)
    assert ev.row_drift({}, norm, 0, ns, _DS("A"), 60) == (None, None, 50)


@pytest.fixture(scope="module")
def long2(study, tmp_path_factory):  # noqa: F811
    """The quick study's train pool and a two-cycle long test."""
    from p3b.generate import generate_trajectory
    d = tmp_path_factory.mktemp("lt2")
    shutil.copytree(study / "train", d / "train")
    (d / "long_test").mkdir()
    pt = dict(POINT_A, index=7, RH_ads=0.45, n_cycles=2)
    assert generate_trajectory("A", pt, "MOF-303", N_z=32, N_c=8, path=d / "long_test" / "t7.npz", n_snap=20).ok
    return d


def test_solver_rows_carry_rh_ads_and_the_drift(long2, monkeypatch):
    from p3b.eval.violations import normalisers, trapezoid_residuals
    from p3b.latent.data import load_set
    from p3b.train.cells import _physics
    f = str(next((long2 / "long_test").glob("*.npz")))
    ds = load_set([f])
    phys = _physics("A", "MOF-303", ds)
    rows = ev.evaluate_files({"C@8": [f]}, ds, phys, 2, 0)
    assert rows[0]["RH_ads"] == pytest.approx(0.45)
    from p3b.materials import step_rh
    assert rows[0]["RH_step"] == pytest.approx(step_rh("MOF-303", POINT_A["T_ads"]), rel=1e-12)
    assert rows[0]["balance_drift_50"] is None and rows[0]["balance_drift_cycle"] is None   # 2 stored cycles
    assert rows[0]["balance_drift_50_signed"] is None
    monkeypatch.setattr(ev, "drift_cycle", lambda n: 1)
    row = ev.evaluate_files({"C@8": [f]}, ds, phys, 2, 0)[0]
    ns = ds.X.shape[2]
    X = ds.X[0, :2].reshape(-1, ds.X.shape[-1])
    r = trapezoid_residuals(X, ds.raw_inputs[0, :2].reshape(X.shape[0], -1), ds.t[0, :2].reshape(-1), phys, "A",
                            ds.n_cells)
    feed = normalisers(ds)["feed_water"][0, 0]
    want = float(r["N"][:ns].abs().sum() / feed)                     # R6 item 21: absolute per-step residuals
    assert row["balance_drift_cycle"] == 1 and row["balance_drift_50"] == pytest.approx(want, rel=1e-12)
    assert row["balance_drift_50_signed"] == pytest.approx(float(r["N"][:ns].sum() / feed), rel=1e-12)


def test_latent_rows_carry_rh_ads_and_the_drift(long2, tmp_path, monkeypatch):
    from p3b.train.cells import Cell, evaluate_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0)
    q = dict(QUICK, n_cycles=2)
    train_cell(c, str(long2), str(tmp_path), _cp(), quick=dict(QUICK))
    monkeypatch.setattr(ev, "drift_cycle", lambda n: 1)
    out = evaluate_cell(c, "long_test", str(long2), str(tmp_path), _cp(), gate={KEY: "pass"}, quick=q)
    rows = json.loads(out.read_text())["rows"]
    assert rows and all(r["RH_ads"] == pytest.approx(0.45) and r["RH_step"] > 0 for r in rows)
    assert all(r["balance_drift_cycle"] == 1 and isinstance(r["balance_drift_50"], float) for r in rows)
    assert all(r["balance_drift_50"] >= abs(r["balance_drift_50_signed"]) for r in rows)
