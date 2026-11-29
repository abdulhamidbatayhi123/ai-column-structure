"""Pre-freeze revision R7 (PREREG 12, R7; Section 6 H3a; Section 10): the design completions.

1. H3a passes for a key only if, on validation and long validation, every projected arm stays within three limits:
   its share of snapshot intervals with a projection defect <= the pilot's defect bound; with an entropy violation
   (production below -tau_S) <= 1e-4; with a water or energy balance violation (above 10 x the reference floor)
   <= 1e-4. The evidence records each share and the worst row per criterion.
2. A Gauss-Newton projection that does not converge is a projection defect, as is an unconverged discrete-gradient
   solve; the pilot's defect bound (runs.h_check) counts the same flags because it uses the same rollout.
4. Pilot outcomes: no passing h of {2, 4} for a key -> 4 and "h_failed"; no passing K -> 8 and "K_failed"; the
   positive control must be SUPPORTED or scripts/pilot_rules.py stops. The stage hashes of phases 0 to 4 are
   unchanged when nothing failed (pilot phase 1 runs under the collected stage 0).
"""
import importlib.util
import json
import os
from types import SimpleNamespace

import pytest
import torch

from p3b.records import derive_h3a, expected_projected_arms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEY = "A_MOF-303"
F64 = torch.float64


# ---- 1. H3a's three limits ------------------------------------------------------------------------------------
def _rows_file(d, counts: dict, n_int=100_000, fixes=()):
    """One results file per projected arm of A-primary: validation and long-validation rows, two trajectories;
    counts {(arm, set, j): {"defect": k, "S": k, "balance": k}} (default 0)."""
    os.makedirs(d, exist_ok=True)
    for arm in expected_projected_arms(KEY):
        base = {"U+proj": "U", "U+F+proj": "U+F"}.get(arm, arm)
        rows = []
        for set_name in ("validation", "long_validation"):
            for j in range(2):
                c = counts.get((arm, set_name, j), {})
                rows.append({"arm": arm, "set": set_name, "seed": 0, "trajectory": j, "n_intervals": n_int,
                             "flags": {"any_defect": c.get("defect", 0)},
                             "violations": {"N": 0, "E": 0, "S": c.get("S", 0)},
                             "balance_violation_intervals": c.get("balance", 0), "failed_cycle": None,
                             "ladder": {"fixes": list(fixes)}})
        meta = {"arm": base, "system": "A", "material": "MOF-303", "size": "full", "seed": 0}
        with open(os.path.join(d, f"{arm.replace('+', 'p')}_{len(fixes)}.json"), "w") as f:
            json.dump({"meta": meta, "rows": rows}, f)


def test_entropy_violations_above_1e4_of_intervals_fail_h3a(tmp_path):
    _rows_file(tmp_path, {("S-L", "validation", 1): {"S": 11}})            # 1.1e-4 of 100,000 intervals
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pending" and rec["fixes"] == ["halve h"]
    ev = rec["evidence"]
    assert ev["failed"] == ["entropy"]
    assert ev["worst"]["entropy"] == {"arm": "S-L", "set": "validation", "seed": 0, "trajectory": 1,
                                      "share": pytest.approx(1.1e-4)}


def test_balance_violations_above_1e4_of_intervals_fail_h3a(tmp_path):
    _rows_file(tmp_path, {("U+proj", "long_validation", 0): {"balance": 20}})
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pending" and rec["evidence"]["failed"] == ["balance"]
    assert rec["evidence"]["worst"]["balance"]["arm"] == "U+proj"


def test_shares_at_the_limits_pass_and_every_share_is_recorded(tmp_path):
    _rows_file(tmp_path, {("S", "validation", 0): {"S": 10, "balance": 10, "defect": 100}})   # 1e-4, 1e-4, 1e-3
    rec = derive_h3a(str(tmp_path), KEY, defect_bound=1e-3, fixes=[])
    assert rec["record"] == "pass"
    ev = rec["evidence"]
    assert ev["limits"] == {"defect": 1e-3, "entropy": 1e-4, "balance": 1e-4}
    assert ev["max_share"] == {"defect": pytest.approx(1e-3), "entropy": pytest.approx(1e-4),
                               "balance": pytest.approx(1e-4)}
    assert set(ev["worst"]) == {"defect", "entropy", "balance"} and ev["failed"] == []
    assert ev["n_rows"] == 4 * len(expected_projected_arms(KEY))


def test_a_clean_key_records_no_worst_row(tmp_path):
    _rows_file(tmp_path, {})
    ev = derive_h3a(str(tmp_path), KEY, 1e-3, [])["evidence"]
    assert ev["worst"] == {"defect": None, "entropy": None, "balance": None}
    assert ev["max_share"] == {"defect": 0.0, "entropy": 0.0, "balance": 0.0}


def test_a_row_without_violation_counts_cannot_decide_h3a(tmp_path):
    _rows_file(tmp_path, {})
    p = next(f for f in os.listdir(tmp_path) if f.startswith("S-M"))
    doc = json.load(open(os.path.join(tmp_path, p)))
    del doc["rows"][0]["balance_violation_intervals"]
    json.dump(doc, open(os.path.join(tmp_path, p), "w"))
    with pytest.raises(ValueError, match="violation"):
        derive_h3a(str(tmp_path), KEY, 1e-3, [])


def test_balance_violation_intervals_count_an_interval_once_and_B_by_energy_alone():
    from p3b.eval.violations import FACTOR, balance_violation_intervals
    floors = {"N": 1.0, "E": 1.0}
    over = 2 * FACTOR
    res = {"N": torch.tensor([over, 0.0, over, 0.0], dtype=F64), "E": torch.tensor([over, over, 0.0, 0.0], dtype=F64)}
    norm = {"feed_water": torch.ones(4, dtype=F64), "energy_scale": torch.ones(4, dtype=F64)}
    assert balance_violation_intervals(res, norm, floors) == 3                # intervals 0, 1, 2; 0 once
    assert balance_violation_intervals({"E": res["E"]}, {"feed_water": None, "energy_scale": norm["energy_scale"]},
                                       {"N": None, "E": 1.0}) == 2          # B: water does not apply


def test_evaluate_rows_carry_the_balance_violation_intervals(tmp_path):
    from torch import nn

    from p3b.eval.evaluate import evaluate
    from p3b.generate import generate_trajectory
    from p3b.latent.data import Standardiser, load_set
    from p3b.latent.functionals import LatentFunctionals
    from p3b.latent.physics import ColumnPhysics
    from p3b.simulate_a import setup_a
    from p3b.train.trainer import Arm

    class Identity(nn.Module):
        def encode(self, x):
            return x

        def decode(self, z):
            return z

    class Still(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, dtype=F64))

        def forward(self, z, feat):
            return torch.zeros_like(z)

    pt = dict(RH_ads=0.40, T_ads=303.15, T_des=353.15, v=0.10, alpha=0.8, beta=0.6, index=0, n_cycles=1)
    p = tmp_path / "A.npz"
    assert generate_trajectory("A", pt, "MOF-303", N_z=32, N_c=8, path=p, n_snap=40).ok
    ds = load_set([p])
    std = Standardiser.fit(ds.X, 8, 3, 2, features=ds.features)
    lf = LatentFunctionals(Identity().decode, std, ColumnPhysics(setup_a(pt, "MOF-303", 8)[0]), "A", 8)
    phys = ColumnPhysics(setup_a(pt, "MOF-303", 8)[0])
    row = evaluate(Arm("U", Still(), Identity(), std, lf), ds, phys, n_cycles=1, h_steps=1,
                   floors={"N": 1e-9, "E": 1e-9}, tau_S=1e-9, seed=0)[0]
    v, b = row["violations"], row["balance_violation_intervals"]
    assert isinstance(b, int) and max(v["N"], v["E"]) <= b <= v["N"] + v["E"]


# ---- 2. unconverged projections are defects ---------------------------------------------------------------------
def test_the_defect_flags_include_unconverged_projections_and_dg_solves():
    from p3b.eval.rollout import DEFECT_FLAGS
    assert {"projection_unconverged", "dg_unconverged", "rank_deficient", "kappa_binds",
            "projection_rank_deficient"} == set(DEFECT_FLAGS)


def _patched_arm(monkeypatch, kind, name, infos, integrator="rk4"):
    """An Arm of `kind` whose step function `name` (in p3b.train.trainer) returns the given infos in turn."""
    from p3b.train import trainer
    calls = iter(infos)
    monkeypatch.setattr(trainer, name, lambda *a, **k: (a[1], next(calls)))
    lf = SimpleNamespace(evaluate=lambda *a, **k: {})
    return trainer.Arm(kind, lambda *a: None, None, None, lf, integrator=integrator)


def _info(conv, key="projection_converged"):
    f = torch.zeros(len(conv), dtype=torch.bool)
    return {"rank_deficient": f, "kappa_binds": f, "projection_rank_deficient": f,
            key: torch.tensor(conv), "Q_E": torch.zeros(len(conv), dtype=F64)}


@pytest.mark.parametrize("name,integrator", [("structured_step", "rk4"), ("dg_structured_step", "discrete-gradient")])
def test_a_structured_step_flags_an_unconverged_projection_in_any_substep(monkeypatch, name, integrator):
    infos = [_info([False, True, True]), _info([True, True, True])]
    if integrator == "discrete-gradient":
        for i in infos:
            i["dg_unconverged"] = torch.zeros(3, dtype=torch.bool)
    arm = _patched_arm(monkeypatch, "S", name, infos, integrator)
    z = torch.zeros(3, 2, dtype=F64)
    _, info = arm.step(z, None, None, torch.ones(3, 1, dtype=F64), h_steps=2)
    assert info["projection_unconverged"].tolist() == [True, False, False]


@pytest.mark.parametrize("name,integrator", [("projected_rk4_step", "rk4"), ("dg_projected_step", "discrete-gradient")])
def test_u_proj_flags_an_unconverged_projection(monkeypatch, name, integrator):
    infos = [_info([True, False], key="converged")]
    if integrator == "discrete-gradient":
        infos[0]["dg_unconverged"] = torch.tensor([True, False])
    arm = _patched_arm(monkeypatch, "U+proj", name, infos, integrator)
    _, info = arm.step(torch.zeros(2, 2, dtype=F64), None, None, torch.ones(2, 1, dtype=F64), h_steps=1)
    assert info["projection_unconverged"].tolist() == [False, True]
    if integrator == "discrete-gradient":
        assert info["dg_unconverged"].tolist() == [True, False]


class _FakeArm:
    """A projected arm whose projection fails to converge in every other interval (no other flag)."""
    kind = "S"
    lf = None

    def __init__(self):
        ident = lambda x: x  # noqa: E731
        self.std = SimpleNamespace(encode=ident, decode=ident, encode_features=ident)
        self.ae = SimpleNamespace(encode=ident, decode=ident)
        self.i = 0

    def step(self, z, feat, raw, dt, h_steps, track=False):
        bad = self.i % 2 == 1
        self.i += 1
        n = z.shape[0]
        return z, {"projection_unconverged": torch.full((n,), bad), "rank_deficient": torch.zeros(n, dtype=torch.bool)}


def _fake_ds(B=1, cycles=1, ns=6, n=3):
    t = torch.arange(cycles * ns, dtype=F64).reshape(1, cycles, ns).expand(B, cycles, ns).clone()
    return SimpleNamespace(X=torch.ones(B, cycles, ns, n, dtype=F64), features=torch.zeros(B, cycles, ns, 2, dtype=F64),
                           raw_inputs=torch.zeros(B, cycles, ns, 2, dtype=F64), t=t)


def test_rollouts_count_unconverged_projections_as_defect_intervals():
    from p3b.eval.rollout import rollout, rollout_batch
    r = rollout(_FakeArm(), _fake_ds(), 0, n_cycles=1, h_steps=1)
    assert r.flags["any_defect"] == 3                                         # intervals 1, 3, 5 of 6
    rb = rollout_batch(_FakeArm(), _fake_ds(B=2), [0, 1], n_cycles=1, h_steps=1)
    assert [x.flags["any_defect"] for x in rb] == [3, 3]


# ---- 4. pilot outcomes ------------------------------------------------------------------------------------------
from p3b.pilot import collect  # noqa: E402
from p3b.pilot.pieces import LR_ARMS, PHASE_KEYS, restrict, stage_sha  # noqa: E402


def _w(d, name, obj, stage=None):
    from p3b.pilot.pieces import _write
    _write(d, name, obj, stage=stage or {})


def test_no_passing_K_uses_8_and_records_it(tmp_path):
    _w(tmp_path, f"data_{KEY}.json", {"css": [3, 4], "decoder_gate": {"16": False, "24": True},
                                      "reference_noise": {"floors": {"N": 1e-6, "E": 1e-7}, "tau_ref": 1e-9,
                                                          "tau_floor": 0.0, "ref_production": [1e-5, -1e-7]}})
    _w(tmp_path, f"cplusl_K_{KEY}.json", {"1": 0.5, "2": 0.4, "4": 0.3, "8": 0.2})
    s = collect.stage(0, tmp_path, keys=(KEY,))
    assert s["K"] == {KEY: 8} and s["K_failed"] is True


def test_a_passing_K_writes_no_failure_key(tmp_path):
    _w(tmp_path, f"data_{KEY}.json", {"css": [3, 4], "decoder_gate": {"16": False, "24": True},
                                      "reference_noise": {"floors": {"N": 1e-6, "E": 1e-7}, "tau_ref": 1e-9,
                                                          "tau_floor": 0.0, "ref_production": [1e-5, -1e-7]}})
    _w(tmp_path, f"cplusl_K_{KEY}.json", {"1": 0.5, "2": 0.004})
    assert "K_failed" not in collect.stage(0, tmp_path, keys=(KEY,))


def _s_piece(d, stage, key, rates):
    _w(d, f"s_{key}.json", {"h_check": {k: {"viol_rate": v, "stiff_ok": True, "h_rho": 1.0} for k, v in rates.items()},
                            "g2": [1.0], "defects_per_step": {"2": [0.0], "4": [0.0]}}, stage)


def test_no_passing_h_uses_4_records_the_key_and_triggers_the_redo(tmp_path):
    s = {"d": {KEY: 24}, "lr": {a: 1e-3 for a in LR_ARMS}, "iterations": 3000}
    _s_piece(tmp_path, s, KEY, {"2": 1.0, "4": 1.0})
    with pytest.raises(RuntimeError, match="redone") as e:                 # 4 != the provisional 2 (R5)
        collect.stage(3, tmp_path, s, keys=(KEY,))
    assert "h_failed" in str(e.value) and KEY in str(e.value)


def test_no_passing_h_at_a_provisional_4_returns_the_stage_with_h_failed(tmp_path, monkeypatch):
    from p3b.pilot import pieces
    monkeypatch.setattr(pieces, "PILOT_H_STEPS", 4)                        # the redo at 4 (R5)
    s = {"d": {KEY: 24}, "lr": {a: 1e-3 for a in LR_ARMS}, "iterations": 3000}
    _s_piece(tmp_path, s, KEY, {"2": 1.0, "4": 1.0})
    out = collect.stage(3, tmp_path, s, keys=(KEY,))
    assert out["h_steps"] == {KEY: 4} and out["h_failed"] == [KEY]
    assert restrict(out, 4)["h_failed"] == [KEY]                           # phase 4 runs under it


def test_the_new_stage_keys_belong_to_their_phases():
    assert "K_failed" in PHASE_KEYS[0] and "h_failed" in PHASE_KEYS[3]


def test_stage_hashes_are_unchanged_when_nothing_failed():
    """Pinned before R7 from results/pilot_stage.json (the collected stage 0 that pilot phase 1 runs under) plus
    synthetic later values: phases 0 to 4 keep their hashes, so no kernel name or recorded stage changes."""
    with open(os.path.join(ROOT, "results", "pilot_stage.json")) as f:
        s = json.load(f)
    s = dict(s, lr={a: 1e-3 for a in LR_ARMS}, iterations=8000, h_steps={"A_MOF-303": 2, "A_Al-fumarate": 2, "B": 2})
    want = ["73848ac4c7e2bcf73e0c4eaeecc68ad76865103c60dd71036feded2a06baac9c",
            "9c6cbc0dab6b0fde000e1692d615a4cc7d024e581261eaeeaf18fcdbd3208edd",
            "07373fd0cc8c235643828dd37dac39cfde36cac03e070965b1f95f03c4a686c9",
            "20374f249b7d9b2ebc8bf121aa125722ed394833ca92be795da667c7ef518008",
            "b21fceba21b50aec615c2c71c36061ee3088680db1204906b0f99c15f26ed6e7"]
    assert [stage_sha(restrict(s, n)) for n in range(5)] == want


# ---- scripts/pilot_rules.py ------------------------------------------------------------------------------------
def _load_rules():
    spec = importlib.util.spec_from_file_location("pilot_rules", os.path.join(ROOT, "scripts", "pilot_rules.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _inputs(d, word="SUPPORTED", h_bad=False, K_bad=False):
    import numpy as np
    rng = np.random.default_rng(0)

    def w(name, obj):
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj, f)
    w("lr_runs.json", {"U": {"0.001": 0.3}, "S": {"0.001": 0.3}})
    w("curves.json", {"U": [[1000, 0.9], [2000, 0.899]], "S": [[1000, 0.9], [2000, 0.899]]})
    bad = {"viol_rate": 1.0, "stiff_ok": True}
    good = {"viol_rate": 0.0, "stiff_ok": True}
    w("h_check.json", {KEY: {"2": good, "4": good}, "B": {"2": bad, "4": bad} if h_bad else {"2": good, "4": good}})
    w("wall_per_iter.json", {"2": {"S": 2.0, "U": 0.5}, "4": {"S": 3.0, "U": 0.5}})
    w("threshold_inputs.json", {KEY: {"floors": {"N": 1e-7, "E": 2e-7}, "ref_production": [1e-4, -1e-6],
                                      "g2": [1.0, 2.0], "defects_per_step": [0.0, 1e-5], "tau_ref": 1e-3,
                                      "tau_floor": 0.0}})
    w("cplusl_K.json", {KEY: {"1": 0.5, "2": 0.5, "4": 0.5, "8": 0.5} if K_bad else {"1": 0.5, "2": 0.005}})
    w("sds.json", {"H1": rng.normal(0, 0.3, (8, 2)).tolist()})
    w("css.json", {KEY: [4, 5]})
    w("decoder_gate.json", {KEY: {"16": False, "24": True}})
    w("positive_control.json", {"word": word})


def test_pilot_rules_use_4_and_8_when_nothing_passes_and_record_it(tmp_path):
    _inputs(tmp_path, h_bad=True, K_bad=True)
    out = _load_rules().main(str(tmp_path), str(tmp_path / "pv.json"))
    assert out["h_steps"] == {KEY: 2, "B": 4} and out["h_failed"] == ["B"]
    assert out["K"] == {KEY: 8} and out["K_failed"] == [KEY]


def test_pilot_rules_record_no_failure_when_everything_passes(tmp_path):
    _inputs(tmp_path)
    out = _load_rules().main(str(tmp_path), str(tmp_path / "pv.json"))
    assert out["h_failed"] == [] and out["K_failed"] == [] and out["positive_control"] == "SUPPORTED"


@pytest.mark.parametrize("word", ["SMALL", "INCONCLUSIVE", "REFUTED", "REFUTED (REVERSED)"])
def test_pilot_rules_stop_unless_the_positive_control_is_supported(tmp_path, word):
    _inputs(tmp_path, word=word)
    with pytest.raises(SystemExit) as e:
        _load_rules().main(str(tmp_path), str(tmp_path / "pv.json"))
    assert e.value.code not in (0, None) and "positive control" in str(e.value.code)
    assert not (tmp_path / "pv.json").exists()                              # no chosen values are written
