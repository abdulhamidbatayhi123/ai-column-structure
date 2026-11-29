"""H6, design decisions (PREREG_P3B_draft.md Section 6, "H6", lines 444-461; R6 item 12, line 554).

Tiny synthetic stand-ins throughout: fake predictors whose productivity surface is known, a cheap fake
reference, and a fake latent arm driven through the study's own batched rollout. One test checks the
grid, Sobol design, arms and benchmark rules against the PREREG; one checks the reference's W_CSS
against the reference gate's release on a tiny real column (N_z = 16, 2 cycles).
"""
from __future__ import annotations

import itertools
import json
import math
import os

import numpy as np
import pytest
import torch

from p3b import h6

MAT = "MOF-303"
SCEN = {"RH_ads": 0.40, "T_ads": 300.0, "v": 0.20, "index": 0}


# ---- known surfaces ------------------------------------------------------------------------------------
def _bump(design, centre):
    """A smooth productivity surface on the scaled box with its peak at `centre` (a design dict)."""
    box = h6.DESIGN_BOX
    d2 = sum(((design[k] - centre[k]) / (box[k][1] - box[k][0])) ** 2 for k in h6.DESIGN_KEYS)
    return 1.0 + math.exp(-4.0 * d2)


def _fake_predictor(surface):
    """predict_w(points) -> W_CSS such that W/(t_A + t_D) equals surface(design) exactly."""
    def predict(points):
        return np.array([surface(p) * h6.cycle_time(p, MAT) for p in points])
    return predict


def _fake_reference(surface, calls=None):
    def ref(point):
        if calls is not None:
            calls.append(dict(point))
        return {"ok": True, "W_css": surface(point) * h6.cycle_time(point, MAT), "css_cycle": 3,
                "W": [], "message": "ok"}
    return ref


# ---- the PREREG rules ----------------------------------------------------------------------------------
def test_grid_sobol_arms_and_benchmark_match_the_prereg():
    from p3b.design import BOXES
    grid = h6.design_grid()
    assert h6.GRID_SHAPE == (6, 6, 5) and len(grid) == 180                       # L446: 6 x 6 x 5
    assert h6.DESIGN_KEYS == ("alpha", "beta", "T_des")                            # L446: over (alpha, beta, T_des)
    axes = {k: sorted({round(g[k], 12) for g in grid}) for k in h6.DESIGN_KEYS}
    assert [len(axes[k]) for k in h6.DESIGN_KEYS] == [6, 6, 5]
    for k in h6.DESIGN_KEYS:                                                      # inside the training box
        lo, hi = BOXES["A"][k]
        assert h6.DESIGN_BOX[k] == (lo, hi)
        assert axes[k][0] == pytest.approx(lo) and axes[k][-1] == pytest.approx(hi)
        assert all(lo - 1e-12 <= x <= hi + 1e-12 for x in axes[k])
    assert len({tuple(g[k] for k in h6.DESIGN_KEYS) for g in grid}) == 180
    # 20 scrambled-Sobol points per scenario (L447-448), fixed seed, reproducible, inside the box
    s0, s0b, s1 = h6.sobol_designs(0), h6.sobol_designs(0), h6.sobol_designs(1)
    assert len(s0) == h6.N_SOBOL == 20 and s0 == s0b and s0 != s1
    for d in s0:
        assert all(h6.DESIGN_BOX[k][0] <= d[k] <= h6.DESIGN_BOX[k][1] for k in h6.DESIGN_KEYS)
    # the five arms (L458), with the design's seeds, never removed by the reduction order (L450)
    from scripts.budget import H6 as BUDGET_H6
    assert h6.H6_ARMS == ("U", "U+F", "S", "C", "C+L")
    assert h6.H6_SEEDS == BUDGET_H6["seeds"]
    assert BUDGET_H6["designs"] == len(grid) and BUDGET_H6["sobol"] == h6.N_SOBOL
    assert h6.C_CELLS == 32
    from p3b.train.cells import REDUCTION_ORDER, apply_reductions, cells
    kept = apply_reductions(cells(), REDUCTION_ORDER)
    assert h6.h6_cells(kept) == h6.h6_cells(cells())
    assert sorted((c.arm, c.seed) for c in h6.h6_cells(cells())) == sorted(
        (a, s) for a in h6.H6_ARMS for s in range(h6.H6_SEEDS[a]))
    # eight scenarios from the registered design file (L444)
    sc = h6.load_scenarios()
    assert len(sc) == 8 and [s["index"] for s in sc] == list(range(8))
    assert all(set(s) >= {"RH_ads", "T_ads", "v"} for s in sc)
    # the benchmark set: the 20 Sobol points plus every arm-seed optimum (L449-451), even when optima coincide
    centre = h6.design_grid()[37]
    surf = lambda d: _bump(d, centre)  # noqa: E731
    optima = {a: {s: dict(centre) for s in range(h6.H6_SEEDS[a])} for a in h6.H6_ARMS}
    calls = []
    rec = h6.benchmark_scenario(SCEN, optima, _fake_reference(surf, calls), n_cycles=3, material=MAT)
    bm = rec["benchmark"]
    assert sum(b["source"] == "sobol" for b in bm) == 20
    assert sum(b["source"] == "optimum" for b in bm) == sum(h6.H6_SEEDS.values()) == 19
    assert len(calls) == 21                                    # identical optima are simulated once
    assert all(c["n_cycles"] == 3 for c in calls)


# ---- search: argmax of a known surface -----------------------------------------------------------------
def test_search_finds_the_known_peak_and_skips_failed_designs():
    grid = h6.design_grid()
    centre = grid[101]
    res = h6.search(SCEN, _fake_predictor(lambda d: _bump(d, centre)), MAT, n_cycles=4)
    assert res["argmax"] == 101 and res["optimum"] == {k: centre[k] for k in h6.DESIGN_KEYS}
    assert len(res["productivity"]) == 180 and res["n_failed"] == 0
    assert res["productivity"][101] == pytest.approx(2.0)
    assert res["t_cycle"][0] == pytest.approx(h6.cycle_time(h6.design_point(SCEN, grid[0], 4), MAT))

    def predict(points):                                        # the peak design fails (non-finite)
        w = _fake_predictor(lambda d: _bump(d, centre))(points)
        w[101] = np.nan
        return w
    res = h6.search(SCEN, predict, MAT, n_cycles=4)
    assert res["argmax"] != 101 and res["n_failed"] == 1 and res["productivity"][101] is None
    flat = h6.search(SCEN, _fake_predictor(lambda d: 1.0), MAT, n_cycles=4)
    assert flat["argmax"] == 0                                  # ties: the first design in grid order
    dead = h6.search(SCEN, lambda pts: np.full(len(pts), np.nan), MAT, n_cycles=4)
    assert dead["argmax"] is None and dead["optimum"] is None and dead["n_failed"] == 180


# ---- regret against a fake reference -------------------------------------------------------------------
def test_regret_end_to_end_with_known_surfaces():
    grid = h6.design_grid()
    centre = grid[77]
    truth = lambda d: _bump(d, centre)  # noqa: E731
    worst = min(range(180), key=lambda i: truth(grid[i]))
    predictors = {
        "U": {s: _fake_predictor(lambda d: -truth(d)) for s in range(5)},          # picks the worst design
        "U+F": {s: _fake_predictor(lambda d: _bump(d, grid[60])) for s in range(5)},
        "S": {s: _fake_predictor(truth) for s in range(5)},                        # a perfect model
        "C": {0: _fake_predictor(truth)},
        "C+L": {s: _fake_predictor(truth) for s in range(3)},
    }
    rec = h6.run_scenario(SCEN, predictors, _fake_reference(truth), n_cycles=3, material=MAT)
    best = max(b["ref_productivity"] for b in rec["benchmark"])
    assert rec["best"] == pytest.approx(best) == pytest.approx(2.0)                # the peak is a grid point
    assert rec["point"] == {"RH_ads": 0.40, "T_ads": 300.0, "v": 0.20}
    assert all(rec["regret"]["S"][str(s)] == pytest.approx(0.0, abs=1e-12) for s in range(5))
    assert rec["regret"]["C"]["0"] == pytest.approx(0.0, abs=1e-12)
    assert rec["regret"]["U"]["0"] == pytest.approx(1.0 - truth(grid[worst]) / 2.0)
    assert rec["regret"]["U+F"]["0"] == pytest.approx(1.0 - truth(grid[60]) / 2.0)
    assert rec["optima"]["U"]["0"]["grid_index"] == worst
    assert all(0.0 <= r <= 1.0 for a in rec["regret"].values() for r in a.values())
    # review M7 (changed expectation: it was None before): an arm whose every design failed has no optimum and
    # the maximal regret 1, flagged; a failed reference run at an optimum stays missing (None)
    predictors["C"] = {0: lambda pts: np.full(len(pts), np.nan)}
    rec2 = h6.run_scenario(SCEN, predictors, _fake_reference(truth), n_cycles=3, material=MAT)
    assert rec2["regret"]["C"]["0"] == 1.0 and rec2["optima"]["C"]["0"]["design"] is None
    assert rec2["optima"]["C"]["0"]["no_finite_design"] is True
    ref_ok = _fake_reference(truth)

    def ref_fails_at_peak(point):                               # the reference fails at the perfect models' optimum
        r = ref_ok(point)
        return dict(r, ok=False, W_css=None) if h6._key(point) == h6._key(centre) else r
    rec3 = h6.run_scenario(SCEN, predictors, ref_fails_at_peak, n_cycles=3, material=MAT)
    assert rec3["regret"]["S"]["0"] is None and rec3["optima"]["S"]["0"].get("no_finite_design") is not True
    assert sum(b["source"] == "optimum" for b in rec2["benchmark"]) == 18
    # the floor-and-log statistic of R6 item 12 can be formed from the record
    from p3b.stats.words import h6_ratio
    assert h6_ratio([rec["regret"]["S"]["0"]], [rec["regret"]["U"]["0"]])[0] < 1.0


# ---- the regret file -----------------------------------------------------------------------------------
def test_regret_file_shape_read_by_the_analysis(tmp_path):
    grid = h6.design_grid()
    records = []
    for i in range(8):
        sc = dict(SCEN, index=i)
        truth = lambda d, i=i: _bump(d, grid[20 * i])  # noqa: E731
        preds = {"U": {s: _fake_predictor(lambda d: _bump(d, grid[5])) for s in range(5)},
                 "U+F": {s: _fake_predictor(truth) for s in range(5)},
                 "S": {s: _fake_predictor(truth) for s in range(5)},
                 "C": {0: _fake_predictor(truth)}, "C+L": {s: _fake_predictor(truth) for s in range(3)}}
        records.append(h6.run_scenario(sc, preds, _fake_reference(truth), n_cycles=3, material=MAT))
    path = h6.write_regret(str(tmp_path / "h6_regret.json"), records[::-1], {"note": "synthetic"})
    with open(path) as f:
        out = json.load(f)
    assert set(out) == {"regret", "scenarios", "meta"}
    assert [s["index"] for s in out["scenarios"]] == list(range(8))                  # sorted by index
    for s in out["scenarios"]:
        assert set(s) >= {"index", "point", "regret", "best", "benchmark", "optima"}
        assert set(s["regret"]) == set(h6.H6_ARMS)
    # the analysis's shape (p3b/stats/analysis.py docstring): {"regret": {arm: {seed: [per scenario]}}}
    for a in h6.H6_ARMS:
        assert sorted(out["regret"][a], key=int) == [str(s) for s in range(h6.H6_SEEDS[a])]
        for s, vals in out["regret"][a].items():
            assert len(vals) == 8
            assert vals == [sc["regret"][a][s] for sc in out["scenarios"]]
    assert out["meta"]["note"] == "synthetic" and out["meta"]["grid_shape"] == [6, 6, 5]
    assert out["meta"]["n_sobol"] == 20 and out["meta"]["arms"] == list(h6.H6_ARMS)
    assert out["meta"]["choices"]                                                   # the open choices, listed
    from p3b.stats.analysis import _h6                # the reader (its AMBIGUITIES became R6_ITEMS at R6)

    class _D:
        files = {"h6_regret.json": out}
    r = _h6(_D(), 2000)
    assert r["n_units"] == 8 and "word" in r


# ---- the latent arms through the study's rollout --------------------------------------------------------
class _IdAE:
    def encode(self, x):
        return x

    def decode(self, z):
        return z


class _FakeArm:
    """A 'latent' arm whose state is the stored state: each step writes log c_out = log(c_in (1 + k (T_in - 293)))
    from the interval's raw inputs (and NaN for T_in above `fail_above`), so W is known in closed form."""
    kind = "U"
    lf = None

    def __init__(self, n, k=0.01, fail_above=None):
        from p3b.latent.data import Standardiser
        self.std = Standardiser(torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64),
                                torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64))
        self.ae, self.k, self.fail_above = _IdAE(), k, fail_above

    def step(self, z, F, R, dt, h_steps, track=False):
        zn = z.clone()
        c_in, T_in = R[:, 0], R[:, 1]
        zn[:, -2] = torch.log(c_in * (1.0 + self.k * (T_in - 293.0)))
        if self.fail_above is not None:
            zn[T_in > self.fail_above] = float("nan")
        return zn, None


def _expected_w(point, n_cycles, k):
    """W of the last cycle: the trapezoid over the desorption snapshots plus a left rectangle for its last
    interval (p3b.eval.metrics.release without a closing state, as evaluate.py scores every arm)."""
    sched = h6.schedule(point, MAT)
    (_, ta, (c_in, T_ads, _)), (_, td, (_, T_des, _)) = sched
    v = point["v"]
    y = np.array([v * c_in * k * (T_ads - 293.0)] + [v * c_in * k * (T_des - 293.0)] * 99)
    dt = td / 100
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * dt) + y[-1] * dt)


def test_latent_w_css_through_the_rollout_matches_closed_form():
    x0 = h6.initial_state_a(SCEN, MAT)
    assert x0.shape == (386,) and torch.isfinite(x0).all()
    c_in = h6.schedule(h6.design_point(SCEN, h6.design_grid()[0], 2), MAT)[0][2][0]
    assert float(torch.exp(x0[-2])) == pytest.approx(1e-4 * c_in, rel=1e-6)        # the pre-wetted outlet
    assert float(torch.exp(x0[-1])) == pytest.approx(SCEN["T_ads"], rel=1e-6)
    grid = h6.design_grid()
    designs = [grid[0], grid[50], grid[179]]
    pts = [h6.design_point(SCEN, d, 2) for d in designs]
    arm = _FakeArm(386)
    W = h6.latent_w_css(arm, pts, MAT, h_steps=1, batch=2)
    for w, p in zip(W, pts):
        assert w == pytest.approx(_expected_w(p, 2, arm.k), rel=1e-9)
    bad = _FakeArm(386, fail_above=355.0)                     # designs with T_des > 355 K fail in their rollout
    Wb = h6.latent_w_css(bad, pts, MAT, h_steps=1)
    assert [math.isfinite(w) for w in Wb] == [p["T_des"] <= 355.0 for p in pts]


# ---- the reference's W_CSS -------------------------------------------------------------------------------
def test_reference_w_css_equals_the_gate_release(monkeypatch):
    """The reference's W per cycle from its cumulative ports equals the reference gate's cycle_release (the W
    of the CSS rule) on the same ports; a cheap fake simulator replaces the 2048-cell column."""
    from p3b import gates, simulate_a
    rng = np.random.default_rng(0)
    n_cyc, ns = 4, 200
    P = np.cumsum(rng.uniform(0.0, 1.0, (n_cyc * ns + 1, 7)), axis=0).reshape(-1, 7)
    stored = P[:-1].reshape(n_cyc, ns, 7)

    def fake_sim(point, material, N_z, n_snap=200, on_cycle=None, column_cls=None):
        assert (N_z, n_snap, int(point["n_cycles"])) == (h6.N_Z_REF, ns, n_cyc)
        for k in range(n_cyc):
            on_cycle(k, np.arange(ns, dtype=float), np.zeros((ns, 4)), stored[k])
        return simulate_a.TrajectoryResult(True, None, "ok", 0.1, [], P[-1].tolist())
    monkeypatch.setattr(simulate_a, "simulate_trajectory_a", fake_sim)
    pt = h6.design_point(SCEN, {"alpha": 0.6, "beta": 0.6, "T_des": 340.0}, n_cyc)
    ref = h6.reference_w_css(pt, MAT)
    assert ref["ok"] and len(ref["W"]) == n_cyc and ref["W_css"] == ref["W"][-1]
    W_gate = gates.cycle_release({"ports_cum": stored, "ports_end": P[-1]})
    np.testing.assert_allclose(ref["W"], W_gate, rtol=1e-12)
    assert ref["css_cycle"] == gates.css_cycle(np.asarray(ref["W"]))

    def failing(point, material, N_z, n_snap=200, on_cycle=None, column_cls=None):
        return simulate_a.TrajectoryResult(False, 2, "RuntimeError: stalled", 0.1, [])
    monkeypatch.setattr(simulate_a, "simulate_trajectory_a", failing)
    bad = h6.reference_w_css(pt, MAT)
    assert not bad["ok"] and bad["W_css"] is None and "stalled" in bad["message"]


# ---- files, jobs and the command line ------------------------------------------------------------------
def test_search_and_reference_files_then_collect(tmp_path):
    grid = h6.design_grid()
    truth = lambda d: _bump(d, grid[90])  # noqa: E731
    sdir, rdir = tmp_path / "search", tmp_path / "ref"
    for sc in range(2):
        for a in h6.H6_ARMS:
            for s in range(h6.H6_SEEDS[a]):
                res = h6.search(dict(SCEN, index=sc), _fake_predictor(truth), MAT, n_cycles=3)
                h6.write_search(str(sdir / f"job_{a}_{s}_{sc}"), a, s, sc, res, {"n_cycles": 3})
    for sc in range(2):                     # each scenario reads only its own searches; a duplicate is refused
        h6.reference_job(sc, str(sdir), str(rdir), n_cycles=3, material=MAT, reference=_fake_reference(truth),
                         scenarios=[dict(SCEN, index=i) for i in range(8)])
    out = h6.collect(str(rdir), str(tmp_path / "h6_regret.json"), expect=2)
    with open(out) as f:
        reg = json.load(f)
    assert [s["index"] for s in reg["scenarios"]] == [0, 1]
    assert reg["regret"]["S"]["0"] == [pytest.approx(0.0, abs=1e-12)] * 2
    h6.write_search(str(sdir / "dup"), "S", 0, 0, res, {"n_cycles": 3})
    with pytest.raises(RuntimeError):
        h6.reference_job(0, str(sdir), str(rdir), n_cycles=3, material=MAT, reference=_fake_reference(truth),
                         scenarios=[dict(SCEN, index=i) for i in range(8)])
    odd = tmp_path / "odd"                                       # a search run at another cycle count
    h6.write_search(str(odd), "S", 1, 1, res, {"n_cycles": 5})
    with pytest.raises(ValueError):
        h6.reference_job(1, str(odd), str(rdir), n_cycles=3, material=MAT, reference=_fake_reference(truth),
                         scenarios=[dict(SCEN, index=i) for i in range(8)])
    # a missing search is recorded, not imputed: the scenario still gets its record
    part = tmp_path / "part"
    h6.write_search(str(part), "U", 0, 1, res, {"n_cycles": 3})
    rec = json.load(open(h6.reference_job(1, str(part), str(tmp_path / "pr"), n_cycles=3, material=MAT,
                                          reference=_fake_reference(truth),
                                          scenarios=[dict(SCEN, index=i) for i in range(8)])))
    assert rec["missing"] and ("S", 0) in [tuple(m) for m in rec["missing"]] and "U" in rec["regret"]


def test_h6_job_specs_run_after_training():
    from kaggle.h6_jobs import h6_jobs
    from kaggle.train_jobs import build_jobs
    from p3b.train.cells import ae_job_name, cells, job_name
    cs = cells()
    js = h6_jobs(cs)
    assert len(js) == 8 * (19 + 1)                                    # 19 searches and 1 reference per scenario
    names = [j["name"] for j in js]
    assert len(set(names)) == len(names) and all(len(n) <= 50 for n in names)
    by = {j["name"]: j for j in js}
    train = {j["name"] for j in build_jobs(cs)["jobs"]}
    for c in h6.h6_cells(cs):
        for sc in range(8):
            j = by[h6.search_job_name(c.arm, c.seed, sc)]
            if c.arm in ("U", "U+F", "S"):
                assert j["depends_on"] == [job_name(c), ae_job_name(c)]
            elif c.arm == "C+L":
                assert j["depends_on"] == [job_name(c)]
            else:
                assert j.get("depends_on", []) == []                  # C is deterministic and untrained
            assert j["expect"] == [h6.search_file_name(c.arm, c.seed, sc)]
            assert j["commands"][0][:2] == ["kaggle/h6_chunk.py", "--search"] and j["threads"] == 1
    for sc in range(8):
        r = by[h6.reference_job_name(sc)]
        assert sorted(r["depends_on"]) == sorted(h6.search_job_name(c.arm, c.seed, sc) for c in h6.h6_cells(cs))
        assert r["expect"] == [h6.reference_file_name(sc)]
    # every producer is in one jobs file with the training jobs (run_queue tracks producers per file)
    for j in js:
        assert all(d in train or d in by for d in j.get("depends_on", []))


def test_h6_chunk_collect_cli(tmp_path):
    from kaggle import h6_chunk
    grid = h6.design_grid()
    truth = lambda d: _bump(d, grid[3])  # noqa: E731
    sdir, rdir = tmp_path / "s", tmp_path / "r"
    for a in h6.H6_ARMS:
        for s in range(h6.H6_SEEDS[a]):
            res = h6.search(SCEN, _fake_predictor(truth), MAT, n_cycles=3)
            h6.write_search(str(sdir), a, s, 0, res, {"n_cycles": 3})
    h6.reference_job(0, str(sdir), str(rdir), n_cycles=3, material=MAT, reference=_fake_reference(truth),
                     scenarios=[dict(SCEN, index=i) for i in range(8)])
    out = tmp_path / "h6_regret.json"
    h6_chunk.main(["--collect", str(rdir), str(out), "--expect", "1"])
    assert json.load(open(out))["scenarios"][0]["index"] == 0


def test_h6_reference_job_reads_the_grid_from_contingency(tmp_path, monkeypatch):
    """Review minor 3: the reference job's N_z is the study's (contingency step 1 halves it), not a fixed 2048."""
    from kaggle import h6_chunk
    seen = []
    monkeypatch.setattr(h6, "reference_job", lambda sc, root, out, n, N_z: seen.append(N_z) or "x")
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"css": {h6.KEY: 13}}))
    base = ["--reference", "0", "--out", str(tmp_path / "o"), "--pilot", str(pilot)]
    h6_chunk.main(base + ["--contingency", str(tmp_path / "none.json")])
    cont = tmp_path / "contingency.json"
    cont.write_text(json.dumps({"steps": [1], "halvings": 1}))
    h6_chunk.main(base + ["--contingency", str(cont)])
    assert seen == [2048, 1024]
