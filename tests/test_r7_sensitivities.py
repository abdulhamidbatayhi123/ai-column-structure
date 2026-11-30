"""The registered descriptive sensitivities built end to end (PREREG 6, "Descriptive sensitivity analyses"; R1, R4,
R7; author's decisions of 2026-11-30, item A):

- degraded data: 1 % multiplicative noise on the stored fields at size 32 (U, U+F, S; 3 seeds);
- the next passing latent dimension (U, U+F, S; 3 seeds; H1 and H4 statistics);
- the plain-MSE autoencoder of the same d (U and S; 3 seeds; H1 and H5 statistics), always run, its decoder-gate
  outcome recorded in its rows and meta and printed beside its results;
- the decoder-only floor (R1), reported beside H1 and H5;
- the tau_S sensitivity (R4): per arm and test trajectory the minimum entropy residual rate and the violation counts
  at tau_S and at the "negative part" reading; the pilot tau_S with a bootstrap interval over pilot trajectories.

Each sensitivity is reported descriptively (exp(HL) with its 90 % pigeonhole interval, beside the primary value of
the same contrast; no words)."""
import importlib.util
import json
import math
import os
import re

import numpy as np
import pytest
import torch

from p3b.train import cells as C
from p3b.train.cells import Cell, ae_job_name, cells, job_name, sensitivity_cells

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEY = "A_MOF-303"
POINT_A = dict(RH_ads=0.40, T_ads=303.15, T_des=353.15, v=0.10, alpha=0.8, beta=0.6, index=0, n_cycles=2)


def _load(path, name, monkeypatch=None):
    import sys
    if monkeypatch is not None:
        monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- the cells, their autoencoders and jobs ---------------------------------------------------------------------
def test_sensitivity_cells_follow_the_prereg():
    sens = sensitivity_cells()
    by = {}
    for c in sens:
        base, kind = c.arm.split("|")
        by.setdefault(kind, set()).add((base, c.size, c.seed))
        assert (c.system, c.material) == ("A", "MOF-303")
    assert by["noise"] == {(a, 32, s) for a in ("U", "U+F", "S") for s in range(3)}
    assert by["d+"] == {(a, "full", s) for a in ("U", "U+F", "S") for s in range(3)}
    assert by["aemse"] == {(a, "full", s) for a in ("U", "S") for s in range(3)}


def test_sensitivity_s_cells_are_evaluated_under_the_keys_fixes_with_their_own_weights():
    from p3b.train.cells import _ladder_of
    c = next(c for c in sensitivity_cells() if c.arm == "S|aemse")
    lad = _ladder_of(c, c.arm, {"h_steps": 2, "kappa": 1e-3, "ladder": ["halve h"]})
    assert lad["h_steps"] == 4 and lad["fixes"] == ["halve h"] and "-x" not in job_name(c)


def test_no_next_passing_d_leaves_the_latent_dimension_sensitivity_out():
    sens = sensitivity_cells(choice={KEY: {"decoder": "mlp", "d": 64, "d_next": None}})
    assert not any(c.arm.endswith("|d+") for c in sens) and any(c.arm.endswith("|aemse") for c in sens)
    assert any(c.arm.endswith("|d+") for c in sensitivity_cells(choice={KEY: {"decoder": "mlp", "d": 32,
                                                                              "d_next": 48}}))


def test_each_sensitivity_kind_and_seed_has_its_own_shared_autoencoder():
    sens = sensitivity_cells()
    names = {}
    for c in sens:
        names.setdefault((c.arm.split("|")[1], c.seed), set()).add((ae_job_name(c), C._ae_file(c)))
    assert all(len(v) == 1 for v in names.values())                     # shared by the kind's arms of one seed
    flat = [next(iter(v)) for v in names.values()]
    assert len({a for a, _ in flat}) == len(flat) == 9                  # 3 kinds x 3 seeds, distinct
    study = {ae_job_name(c) for c in cells()} | {C._ae_file(c) for c in cells()}
    assert not any(a in study or f in study for a, f in flat)           # never a study autoencoder
    assert ae_job_name(Cell("S|aemse", "A", "MOF-303", "full", 1)) == "p3b-ae-a-m303-full-s1-aemse"
    assert C._ae_file(Cell("U|noise", "A", "MOF-303", 32, 2)) == "ae_A_MOF-303_32_s2_noise.pt"
    assert all(re.fullmatch(r"[a-z0-9-]{5,50}", job_name(c)) for c in sens)
    assert len({job_name(c) for c in sens}) == len(sens)


def test_training_jobs_depend_on_the_sensitivity_autoencoder(monkeypatch):
    tj = _load("kaggle/train_jobs.py", "train_jobs", monkeypatch)
    sens = sensitivity_cells()
    jobs = {j["name"]: j for j in tj.build_jobs(cells() + sens, kit_slug="o/kit")["jobs"]}
    for c in sens:
        j = jobs[job_name(c)]
        assert j["depends_on"] == [ae_job_name(c)]
        ae = jobs[ae_job_name(c)]
        assert ae["commands"] == [["kaggle/train_chunk.py", "--ae", ae_job_name(c), "--out", "OUT"]]
        assert ae["expect"] == [C._ae_file(c)]
    assert set(tj.study_cells()) == set(cells()) | set(sensitivity_cells())


def test_evaluation_jobs_of_the_sensitivities_and_none_of_floor_ood_or_cost(monkeypatch):
    tj = _load("kaggle/train_jobs.py", "train_jobs", monkeypatch)
    sens = sensitivity_cells()
    jobs = tj.evaluation_jobs(cells() + sens, kit_slug="o/kit", h6=False)["jobs"]
    ev = {j["name"]: j for j in jobs if "--evaluate" in j["commands"][0]}
    for c in sens:
        n = f"{job_name(c)}-longtest"
        assert ev[n]["depends_on"] == [job_name(c), ae_job_name(c)]
    sens_ae = {ae_job_name(c) for c in sens}
    other = [j for j in jobs if any(k in j["commands"][0] for k in ("--floor", "--decoder-ood", "--cost"))]
    assert not any(set(j.get("depends_on", [])) & sens_ae for j in other)
    assert not any(job_name(c) in j.get("depends_on", []) for c in sens for j in other)


def test_degraded_data_is_one_percent_multiplicative_noise_on_the_stored_state(tmp_path):
    from p3b.generate import generate_trajectory
    from p3b.latent.data import load_set
    p = tmp_path / "A.npz"
    assert generate_trajectory("A", POINT_A, "MOF-303", N_z=32, N_c=8, path=p, n_snap=40).ok
    ds = load_set([p])
    a, b, c = C.degraded(ds, 0), C.degraded(ds, 0), C.degraded(ds, 1)
    assert torch.equal(a.X, b.X) and not torch.equal(a.X, c.X)          # deterministic per seed
    rel = torch.exp(a.X - ds.X) - 1.0                                    # A stores logs: multiplicative in physical units
    assert abs(float(rel.std()) - 0.01) < 0.001 and abs(float(rel.mean())) < 0.001
    assert torch.equal(a.t, ds.t) and torch.equal(a.raw_inputs, ds.raw_inputs) and torch.equal(a.W_ref, ds.W_ref)
    assert torch.equal(ds.X, load_set([p]).X)                            # the input is not modified


def test_degraded_data_multiplies_system_b_temperatures():
    X = torch.full((2, 1, 4, 6), 300.0, dtype=torch.float64)
    out = C._degrade_X(X, "B", 0)
    rel = out / X - 1.0
    assert abs(float(rel.std()) - 0.01) < 0.005 and not torch.equal(out, X)


def test_cell_pilot_of_the_sensitivities(monkeypatch):
    tc = _load("kaggle/train_chunk.py", "train_chunk", monkeypatch)
    pilot = {"lr": {"U": 1e-3, "S": 1e-3}, "iterations": 10, "h_steps": {KEY: 2}, "K": {}, "css": {KEY: 9},
             "thresholds": {KEY: {"kappa": 1.0, "tau_S": 1e-6, "violation_N": 1e-5, "violation_E": 1e-5}},
             "tau_S_sensitivity": {KEY: {"tau_S_alt": 2e-6, "tau_S_boot90": [1e-6, 3e-6]}}}
    choice = {KEY: {"decoder": "mlp", "d": 32, "d_next": 48}}
    get = lambda arm: tc.cell_pilot(Cell(arm, "A", "MOF-303", "full", 0), pilot, choice)  # noqa: E731
    assert get("S|d+")["d"] == 48 and get("U|aemse")["d"] == 32 and get("S")["d"] == 32
    assert get("U|aemse")["css"] == 9
    assert get("S")["tau_S_alt"] == 2e-6
    with pytest.raises(RuntimeError, match="next"):
        tc.cell_pilot(Cell("S|d+", "A", "MOF-303", "full", 0), pilot, {KEY: {"decoder": "mlp", "d": 64,
                                                                              "d_next": None}})


def test_decoder_choice_records_the_next_passing_d(tmp_path):
    from p3b.train.cells import gate_specs
    dc = _load("scripts/decoder_choice.py", "decoder_choice")
    specs = [s for s in gate_specs(cells(), "mlp") if s["system"] == "A" and s["material"] == "MOF-303"]
    for s in specs:                                                     # 32 and 64 pass, 48 fails
        passed = s["d"] in (32, 64)
        (tmp_path / f"gate_{s['name']}.json").write_text(json.dumps({**s, "key": KEY, "passed": passed}))
    out = dc.main(str(tmp_path), str(tmp_path / "c.json"), keys=(KEY,))
    assert out[KEY] == {"decoder": "mlp", "d": 32, "d_next": 64}


# ---- one tiny sensitivity cell end to end ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from p3b.generate import generate_trajectory
    data = tmp_path_factory.mktemp("sens") / "data"
    splits = (("train", [POINT_A, dict(POINT_A, RH_ads=0.3, index=1)]), ("validation", [dict(POINT_A, index=2)]),
              ("long_validation", [dict(POINT_A, index=3)]), ("long_test", [dict(POINT_A, index=4)]))
    for split, pts in splits:
        (data / split).mkdir(parents=True)
        for pt in pts:
            assert generate_trajectory("A", pt, "MOF-303", N_z=32, N_c=8, path=data / split / f"{pt['index']}.npz",
                                       n_snap=40).ok
    return data


Q = dict(ae_epochs=2, ae_width=16, width=16, n_windows=2, n_steps=3, n_cycles=1, pool_size=2, long_from=0)
PILOT = {"lr": {"U": 1e-3, "S": 1e-3, "U+F": 1e-3}, "iterations": 2, "h_steps": 1, "d": 6, "kappa": 1e-3,
         "floors": {"N": 1e-6, "E": 1e-6}, "tau_S": 1e-6, "tau_S_alt": 2e-6, "css": 9}


def test_a_plain_mse_cell_trains_its_autoencoder_without_the_balance_term_and_records_the_gate(tiny, tmp_path,
                                                                                               monkeypatch):
    from p3b.latent import autoencoder as AE
    weights = []
    orig = AE.fit_autoencoder

    def spy(*a, **k):
        weights.append(k.get("weight", AE.BALANCE_WEIGHT))
        return orig(*a, **k)
    monkeypatch.setattr(AE, "fit_autoencoder", spy)
    cell = Cell("U|aemse", "A", "MOF-303", "full", 0)
    out = C.train_cell(cell, str(tiny), str(tmp_path / "out"), PILOT, quick=Q)
    res = json.loads(out.read_text())
    assert weights == [0.0]
    g = res["meta"]["ae_gate"]
    assert isinstance(g["passed"], bool) and "gate" in g and "gate_long" in g        # css 9 > 6: long validation too
    assert {r["arm"] for r in res["rows"]} == {"U|aemse"}
    assert all(r["ae_gate_passed"] == g["passed"] for r in res["rows"])
    assert (tmp_path / "out" / "ae_A_MOF-303_full_s0_aemse.pt").exists()
    ev = C.evaluate_cell(cell, "long_test", str(tiny), str(tmp_path / "out"), PILOT, {KEY: "pass"}, quick=Q)
    er = json.loads(ev.read_text())
    assert er["meta"]["ae_gate"] == g and all(r["ae_gate_passed"] == g["passed"] for r in er["rows"])


def test_a_degraded_data_cell_trains_on_noisy_data(tiny, tmp_path, monkeypatch):
    from p3b.latent import autoencoder as AE
    seen = []
    orig = AE.fit_autoencoder

    def spy(model, ds, *a, **k):
        seen.append(ds.X.clone())
        return orig(model, ds, *a, **k)
    monkeypatch.setattr(AE, "fit_autoencoder", spy)
    from p3b.latent.data import load_set
    cell = Cell("S|noise", "A", "MOF-303", 32, 1)
    out = C.train_cell(cell, str(tiny), str(tmp_path / "out"), PILOT, quick=Q)
    clean = load_set(C._train_files(str(tiny), 32, 2)[0]).X
    assert torch.equal(seen[0], C.degraded(load_set(C._train_files(str(tiny), 32, 2)[0]), 1).X)
    assert not torch.equal(seen[0], clean)
    res = json.loads(out.read_text())
    assert res["meta"]["degraded"] == {"noise": 0.01, "seed": C.NOISE_SEED + 1}
    assert {r["arm"] for r in res["rows"]} == {"S|noise"}


# ---- tau_S sensitivity fields on every arm's rows (R4) -----------------------------------------------------------
def test_rows_carry_the_minimum_entropy_rate_and_the_alternative_violation_count(tiny):
    from p3b.eval.evaluate import evaluate, evaluate_files
    from p3b.latent.data import Standardiser, load_set
    from p3b.latent.functionals import LatentFunctionals
    from p3b.train.trainer import Arm
    from torch import nn

    class Identity(nn.Module):
        def encode(self, x):
            return x

        def decode(self, z):
            return z

    class Still(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, dtype=torch.float64))

        def forward(self, z, feat):
            return torch.zeros_like(z)

    files = sorted((tiny / "long_test").glob("*.npz"))
    ds = load_set(files)
    phys = C._physics("A", "MOF-303", ds)
    std = Standardiser.fit(ds.X, 8, 3, 2, features=ds.features)
    lf = LatentFunctionals(Identity().decode, std, phys, "A", 8)
    rows = evaluate(Arm("U", Still(), Identity(), std, lf), ds, phys, 1, 1, {"N": 1e-9, "E": 1e-9}, 1e-9, 0,
                    tau_S_alt=1e300)
    r = rows[0]
    assert isinstance(r["entropy_rate_min"], float) and r["violations_S_alt"] == 0
    rows = evaluate(Arm("U", Still(), Identity(), std, lf), ds, phys, 1, 1, {"N": 1e-9, "E": 1e-9}, 1e-9, 0)
    assert rows[0]["violations_S_alt"] is None                           # no alternative threshold given
    sol = evaluate_files({"C@32": [str(files[0])]}, ds, phys, 1, 0, {"N": 1e-9, "E": 1e-9}, 1e-9, tau_S_alt=-1e300)
    assert isinstance(sol[0]["entropy_rate_min"], float)
    assert sol[0]["violations_S_alt"] == sol[0]["violations_intervals"]  # every interval below -tau = +1e300


def test_the_pilot_tau_S_sensitivity():
    from p3b.pilot import rules
    rng = np.random.default_rng(0)
    prod = rng.normal(1e-4, 2e-5, (8, 50))
    prod[:, ::10] *= -1                                                 # some negative intervals
    out = rules.tau_S_sensitivity(prod.ravel().tolist(), 1e-9, 8, draws=200)
    neg_part = np.maximum(0.0, -prod.ravel())
    assert out["tau_S_alt"] == pytest.approx(max(10 * np.percentile(neg_part, 99.9), 1e-9))
    tau = rules.tau_S_from(prod.ravel(), 1e-9)
    lo, hi = out["tau_S_boot90"]
    assert lo <= tau <= hi and out["draws"] == 200 and out["n_traj"] == 8
    bad = rules.tau_S_sensitivity([1.0, 2.0, 3.0], 0.0, 2)
    assert "not computable" in bad


def test_pilot_rules_write_the_tau_S_sensitivity(tmp_path):
    from test_r7_design import _inputs, _load_rules                    # tests/ is on sys.path (rootdir import)
    _inputs(tmp_path)
    out = _load_rules().main(str(tmp_path), str(tmp_path / "pv.json"))
    t = out["tau_S_sensitivity"][KEY]
    assert set(t) == {"tau_S_alt", "tau_S_boot90", "draws", "n_traj"} and t["n_traj"] == 2 and t["draws"] == 2000


# ---- the analysis report ----------------------------------------------------------------------------------------
def _dump(root, name, meta, rows):
    with open(os.path.join(root, name), "w") as f:
        json.dump({"meta": dict(meta, commit="synthetic"), "rows": rows}, f)


def _rows(arm, set_name, seed, f, n_t, n_c, extra=None):
    out = []
    for t in range(n_t):
        base = 0.02 * math.exp(0.3 * math.sin(t + 1))
        e = 0.5 * base * f
        out.append({"arm": arm, "trajectory": t, "seed": seed, "set": set_name, "design_index": t,
                    "e": [e] * n_c, "eps": [base * f] * n_c, "failed_cycle": None,
                    "violations": {"N": 0, "E": 0, "S": 1}, "flags": {"any_defect": 0},
                    "entropy_rate_min": -1e-3 * (t + 1), "violations_S_alt": 0, "n_intervals": 200 * n_c,
                    **(extra or {})})
    return out


SETS = {"long_test": (48, 60), "ood": (24, 30)}


def _world(root, aemse_gate=(True, False, True)):
    """Primary S and U (full: 5 seeds, size 32: 5 seeds) and U+F; the three sensitivities' cells (3 seeds)."""
    os.makedirs(root, exist_ok=True)
    expected = {}

    def cell(arm, size, seed, f, sets, extra=None):
        meta = {"arm": arm, "system": "A", "material": "MOF-303", "size": size, "seed": seed}
        for s in sets:
            n_t, n_c = SETS[s]
            _dump(root, f"{arm.replace('|', '-').replace('+', 'p')}_{size}_{seed}_{s}.json", dict(meta, set=s),
                  _rows(arm, s, seed, f, n_t, n_c, extra))
        expected.setdefault((KEY, size, arm), []).append(seed)
    for size in ("full", 32):
        for s in range(5):
            cell("U", size, s, 1.0, SETS)
            cell("U+F", size, s, 0.9, SETS)
            cell("S", size, s, 0.5, SETS)
    for s in range(3):
        for a, f in (("U", 1.0), ("U+F", 0.9), ("S", 0.6)):
            cell(f"{a}|noise", 32, s, f, ["long_test"])
            cell(f"{a}|d+", "full", s, f * 0.9, ["long_test"])
        for a, f in (("U", 1.0), ("S", 0.7)):
            cell(f"{a}|aemse", "full", s, f, SETS, {"ae_gate_passed": aemse_gate[s]})
    for s in range(5):                                                  # the decoder-only floor of the study AEs
        for set_name, (n_t, n_c) in SETS.items():
            rows = [{"floor": fl, "trajectory": t, "seed": s, "set": set_name, "e": [0.004] * n_c,
                     "eps": [0.005 if fl == "U" else 0.006] * n_c} for fl in ("U", "projected") for t in range(n_t)]
            _dump(root, f"floor_{s}_{set_name}.json", {"kind": "decoder_floor", "system": "A", "material": "MOF-303",
                                                       "size": "full", "seed": s, "set": set_name}, rows)
    return {k: sorted(v) for k, v in expected.items()}


def _data(root, expected, files=None):
    from p3b.stats.analysis import _Data, load_results
    for name, obj in (files or {}).items():
        with open(os.path.join(root, name), "w") as f:
            json.dump(obj, f)
    return _Data(load_results(root), expected)


def test_each_sensitivity_is_reported_as_a_ratio_with_its_interval_beside_the_primary(tmp_path):
    from p3b.stats.analysis import _sensitivities
    expected = _world(str(tmp_path))
    rep = _sensitivities(_data(str(tmp_path), expected), 150)
    assert set(rep) == {"degraded data", "next latent dimension", "plain-MSE autoencoder"}
    d = rep["degraded data"]["contrasts"]
    assert set(d) == {"S|noise vs U|noise eps_50 (size 32)", "S|noise vs U|noise mean e_1..6 (size 32)",
                      "S|noise vs U+F|noise eps_50 (size 32)", "S|noise vs U+F|noise mean e_1..6 (size 32)"}
    one = d["S|noise vs U|noise eps_50 (size 32)"]
    assert one["ratio"] == pytest.approx(0.6) and one["seeds"] == [0, 1, 2]
    assert one["ci90_ratio"][0] <= one["ratio"] <= one["ci90_ratio"][1]
    assert one["primary"]["contrast"] == "S vs U" and one["primary"]["ratio"] == pytest.approx(0.5)
    assert "word" not in one and "word" not in one["primary"]
    assert set(rep["next latent dimension"]["contrasts"]) == {
        "S|d+ vs U|d+ eps_50", "S|d+ vs U|d+ mean e_1..6", "S|d+ vs U+F|d+ eps_50", "S|d+ vs U+F|d+ mean e_1..6"}
    a = rep["plain-MSE autoencoder"]
    assert set(a["contrasts"]) == {"S|aemse vs U|aemse eps_50", "S|aemse vs U|aemse eps_20"}
    assert a["contrasts"]["S|aemse vs U|aemse eps_20"]["primary"]["ratio"] == pytest.approx(0.5)
    g = a["autoencoder_gate"]
    assert g["passed"] == {"0": True, "1": False, "2": True} and g["all_passed"] is False
    assert "fails the decoder gate" in g["note"] and "1" in g["note"]


def test_a_sensitivity_not_produced_is_said_so(tmp_path):
    from p3b.stats.analysis import _sensitivities
    expected = _world(str(tmp_path))
    expected = {k: v for k, v in expected.items() if not k[2].endswith("|d+")}
    rep = _sensitivities(_data(str(tmp_path), expected, {"decoder_choice.json": {
        KEY: {"decoder": "mlp", "d": 64, "d_next": None}}}), 150)
    assert "not produced" in rep["next latent dimension"]
    assert "no latent dimension above" in rep["next latent dimension"]["not produced"]


def test_the_decoder_only_floor_is_reported_beside_h1_and_h5(tmp_path):
    from p3b.stats.analysis import _floor_report
    expected = _world(str(tmp_path))
    rep = _floor_report(_data(str(tmp_path), expected), KEY)
    assert set(rep) == {"H1", "H5"}
    assert rep["H1"]["statistic"] == "eps_50" and rep["H5"]["statistic"] == "eps_20"
    assert rep["H1"]["floor"]["U"]["mean"] == pytest.approx(0.005)
    assert rep["H5"]["floor"]["projected"]["mean"] == pytest.approx(0.006)
    assert rep["H1"]["arms"]["S"]["mean"] < rep["H1"]["arms"]["U"]["mean"]


def test_the_tau_S_sensitivity_is_reported_per_arm_with_the_pilot_interval(tmp_path):
    from p3b.stats.analysis import _tau_report
    expected = _world(str(tmp_path))
    pv = {"thresholds": {KEY: {"tau_S": 3e-4}},
          "tau_S_sensitivity": {KEY: {"tau_S_alt": 1e-4, "tau_S_boot90": [2e-4, 4e-4], "draws": 2000, "n_traj": 8}}}
    rep = _tau_report(_data(str(tmp_path), expected, {"pilot_values.json": pv}), KEY)
    s = rep["arms"]["S full long_test"]
    assert s["entropy_rate_min"]["min"] == pytest.approx(-1e-3 * 48)
    assert s["violations_tau_S"] == 48 * 5 and s["violations_tau_S_alt"] == 0 and s["intervals"] == 48 * 5 * 12000
    assert rep["pilot"] == {"tau_S": 3e-4, "tau_S_alt": 1e-4, "tau_S_boot90": [2e-4, 4e-4], "draws": 2000,
                            "n_traj": 8}


def test_pilot_outcomes_are_printed_and_a_missing_pilot_file_listed(tmp_path):
    from p3b.stats.analysis import _pilot_outcomes
    d = _data(str(tmp_path), {}, {"pilot_values.json": {"h_failed": ["B"], "K_failed": ["A_MOF-303"]}})
    rep = _pilot_outcomes(d)
    assert rep["h_failed"] == ["B"] and rep["K_failed"] == ["A_MOF-303"]
    assert any("B" in s and "4 RK4 steps" in s for s in rep["statements"])
    assert any("A_MOF-303" in s and "C+L does not reproduce C within 1 %" in s for s in rep["statements"])
    empty = tmp_path / "empty"
    empty.mkdir()
    d2 = _data(str(empty), {})
    assert "not available" in _pilot_outcomes(d2) and {"file": "pilot_values.json"} in d2.missing
