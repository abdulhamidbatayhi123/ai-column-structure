"""The adversarial read of R7 at 003be66 (author's decisions of 2026-11-30, items 1 to 9):

1. H3a's entropy limit applies only to the arms with the entropy (inequality) correction, S, S-M and S-L; the defect
   and balance limits to every projected arm.
2. Rates are pooled per arm and set (violation or defect intervals summed over every trajectory and seed, over the
   summed intervals), compared "at most" with 1e-4 and the defect bound; H3a is judged on full-data cells only, from
   the cell list after reductions. Defect bound = min(max(10 x p99.9, 1e-4), 1e-3).
3. A failed rollout counts all its intervals as defect intervals (its scored intervals in the entropy and balance
   rates, as recorded); a LinAlgError inside the projection sets a defect flag and does not crash.
4. The ladder is ("halve h", "discrete-gradient integrator"), both rollout-only: no retraining, no -x cells, no
   ceiling stop; the re-evaluation is priced as a contingency in session hours; H6's S search uses the ladder at
   rollout.
5. balance_project converges at |c - target| <= 1e-12 |target| + 1e-12 x the physical normaliser, passed from the
   rollouts (energy scale, feed water).
6. The positive control passes on SUPPORTED or SMALL (tests/test_r7_design.py).
7. The h-redo revision does not redo phase 0.
8. The s_ piece records DEFECT_FLAGS; the collector refuses one that differs.
9. projection_converged means every substep converged.
"""
import importlib.util
import inspect
import json
import os
from types import SimpleNamespace

import pytest
import torch

from p3b.records import H3A_LADDER, derive_h3a, expected_projected_cells, h3a_final

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEY = "A_MOF-303"
F64 = torch.float64
N = 10_000                          # snapshot intervals per row


# ---- 1, 2, 3: H3a's pooled rule ------------------------------------------------------------------------------------
def _write(d, counts=None, fixes=(), size="full", skip=(), failed=None, n=N):
    """Rows of every expected full-data projected arm and seed of A-primary on both sets, two trajectories each;
    counts {(arm, set, seed, traj): {"defect", "S", "balance"}}; skip {(arm, seed)} not written; failed
    {(arm, set, seed, traj): cycle}."""
    os.makedirs(d, exist_ok=True)
    counts, failed = counts or {}, failed or {}
    for arm, seeds in expected_projected_cells(KEY).items():
        for s in seeds:
            if (arm, s) in skip:
                continue
            rows = []
            for set_name in ("validation", "long_validation"):
                for j in range(2):
                    c = counts.get((arm, set_name, s, j), {})
                    fc = failed.get((arm, set_name, s, j))
                    rows.append({"arm": arm, "set": set_name, "seed": s, "trajectory": j, "n_intervals": n,
                                 "scored_intervals": n if fc is None else n // 2, "failed_cycle": fc,
                                 "flags": {"any_defect": c.get("defect", 0)},
                                 "violations": {"N": 0, "E": 0, "S": c.get("S", 0)},
                                 "balance_violation_intervals": c.get("balance", 0),
                                 "ladder": {"fixes": list(fixes)}})
            meta = {"system": "A", "material": "MOF-303", "size": size, "seed": s}
            name = f"{arm.replace('+', 'p')}_{size}_{s}_{len(fixes)}.json"
            with open(os.path.join(d, name), "w") as f:
                json.dump({"meta": meta, "rows": rows}, f)


def test_the_expected_cells_are_the_full_data_projected_cells_after_reductions():
    exp = expected_projected_cells(KEY)
    assert set(exp) == {"S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj"}
    assert exp["S"] == [0, 1, 2, 3, 4] and exp["U+proj"] == [0, 1, 2, 3, 4]
    assert "S-Pi" not in expected_projected_cells(KEY, reductions=["S-Pi"])
    assert set(expected_projected_cells("B", reductions=["System B S-L"])) == {"S", "U+F+proj"}


def test_the_entropy_limit_applies_to_the_corrected_arms_only(tmp_path):
    bad = {(a, "validation", s, j): {"S": 100} for a in ("S-Pi", "U+proj", "U+F+proj") for s in range(5)
           for j in range(2)}                                              # 1e-2 of their intervals
    _write(tmp_path, bad)
    rec = derive_h3a(str(tmp_path), KEY, 1e-3, [])
    assert rec["record"] == "pass"
    assert set(rec["evidence"]["rates"]["entropy"]) == {f"{a} {s}" for a in ("S", "S-M", "S-L")
                                                        for s in ("validation", "long_validation")}
    _write(tmp_path / "b", {("S-M", "long_validation", s, j): {"S": 3} for s in range(5) for j in range(2)})
    rec = derive_h3a(str(tmp_path / "b"), KEY, 1e-3, [])                  # 3e-4 pooled
    assert rec["record"] == "pending" and rec["evidence"]["failed"] == ["entropy"]
    assert rec["evidence"]["worst"]["entropy"]["arm"] == "S-M"


def test_rates_are_pooled_per_arm_and_set(tmp_path):
    _write(tmp_path, {("S", "validation", 2, 1): {"S": 9, "balance": 9, "defect": 90}})   # one row 9e-4 / 9e-3
    rec = derive_h3a(str(tmp_path), KEY, 1e-3, [])
    assert rec["record"] == "pass"                                          # pooled over 10 rows: 9e-5, 9e-4
    r = rec["evidence"]["rates"]
    assert r["entropy"]["S validation"] == pytest.approx(9 / (10 * N))
    assert r["defect"]["S validation"] == pytest.approx(90 / (10 * N))
    assert r["balance"]["S long_validation"] == 0.0
    _write(tmp_path / "b", {("S", "validation", s, j): {"balance": 2} for s in range(5) for j in range(2)})
    rec = derive_h3a(str(tmp_path / "b"), KEY, 1e-3, [])                  # 2e-4 pooled
    assert rec["record"] == "pending" and rec["evidence"]["failed"] == ["balance"]
    assert rec["evidence"]["worst"]["balance"] == {"arm": "S", "set": "validation", "rate": pytest.approx(2e-4),
                                                   "intervals": 10 * N}


def test_at_the_limits_it_passes(tmp_path):
    _write(tmp_path, {("S", "validation", s, j): {"S": 1, "balance": 1, "defect": 10} for s in range(5)
                      for j in range(2)})
    assert derive_h3a(str(tmp_path), KEY, 1e-3, [])["record"] == "pass"


def test_only_full_data_cells_count(tmp_path):
    _write(tmp_path)
    _write(tmp_path, {(a, s_, sd, j): {"defect": N} for a in ("S",) for s_ in ("validation", "long_validation")
                      for sd in range(5) for j in range(2)}, size=32)
    assert derive_h3a(str(tmp_path), KEY, 1e-3, [])["record"] == "pass"


def test_a_reduced_arm_is_not_demanded_but_a_missing_seed_is(tmp_path):
    _write(tmp_path, skip={("S-Pi", s) for s in range(5)})
    with pytest.raises(ValueError, match="S-Pi"):
        derive_h3a(str(tmp_path), KEY, 1e-3, [])
    assert derive_h3a(str(tmp_path), KEY, 1e-3, [], reductions=["S-Pi"])["record"] == "pass"
    _write(tmp_path / "b", skip={("S", 3)})
    with pytest.raises(ValueError, match="S.*3"):
        derive_h3a(str(tmp_path / "b"), KEY, 1e-3, [])


def test_a_failed_rollout_counts_all_its_intervals_as_defects(tmp_path):
    _write(tmp_path, {("U+proj", "validation", 0, 0): {"S": 1}}, failed={("U+proj", "validation", 0, 0): 3})
    rec = derive_h3a(str(tmp_path), KEY, 1e-3, [])
    assert rec["evidence"]["rates"]["defect"]["U+proj validation"] == pytest.approx(N / (10 * N))
    assert rec["record"] == "pending" and rec["evidence"]["failed"] == ["defect"]
    _write(tmp_path / "b", {("S", "validation", 0, 0): {"S": 4}}, failed={("S", "validation", 0, 0): 3})
    ev = derive_h3a(str(tmp_path / "b"), KEY, 1.0, [])["evidence"]
    assert ev["rates"]["entropy"]["S validation"] == pytest.approx(4 / (9 * N + N // 2))   # scored intervals


def test_the_two_step_ladder_and_no_ceiling_stop(tmp_path):
    assert H3A_LADDER == ("halve h", "discrete-gradient integrator")
    assert "ceiling_ok" not in inspect.signature(derive_h3a).parameters
    _write(tmp_path, {("S", "validation", 0, 0): {"defect": N}}, fixes=H3A_LADDER)
    assert derive_h3a(str(tmp_path), KEY, 1e-3, list(H3A_LADDER))["record"] == "defect"
    _write(tmp_path / "b", {("S", "validation", 0, 0): {"defect": N}}, fixes=("halve h",))
    rec = derive_h3a(str(tmp_path / "b"), KEY, 1e-3, ["halve h"])
    assert rec["record"] == "pending" and rec["fixes"] == list(H3A_LADDER)
    with pytest.raises(PermissionError):
        h3a_final({KEY: {"record": "defect", "fixes": ["halve h"], "stopped": "ceiling"}}, KEY)


def test_the_defect_bound_has_a_floor_of_1e4():
    from p3b.pilot import rules
    th = lambda d: rules.thresholds({"N": 1e-7}, [1e-4, -1e-6], [1.0], d, 1e-3, 0.0)["defect_bound"]  # noqa: E731
    assert th([0.0] * 100) == 1e-4 and th([3e-5] * 100) == pytest.approx(3e-4) and th([1.0]) == 1e-3


# ---- 3: a LinAlgError in the projection is a defect, not a crash -------------------------------------------------
class _Raiser:
    kind, lf = "S", None

    def __init__(self, at=2):
        ident = lambda x: x  # noqa: E731
        self.std = SimpleNamespace(encode=ident, decode=ident, encode_features=ident)
        self.ae = SimpleNamespace(encode=ident, decode=ident)
        self.i, self.at = 0, at

    def step(self, z, feat, raw, dt, h_steps, track=False):
        self.i += 1
        if self.i >= self.at:                          # from the second interval on (a batch retry raises too)
            raise torch.linalg.LinAlgError("svd did not converge")
        return z, {"rank_deficient": torch.zeros(z.shape[0], dtype=torch.bool)}


def _fake_ds(B=1, ns=6):
    t = torch.arange(ns, dtype=F64).reshape(1, 1, ns).expand(B, 1, ns).clone()
    return SimpleNamespace(X=torch.ones(B, 1, ns, 3, dtype=F64), features=torch.zeros(B, 1, ns, 2, dtype=F64),
                           raw_inputs=torch.zeros(B, 1, ns, 2, dtype=F64), t=t)


def test_a_linalg_error_in_the_projection_sets_a_defect_flag():
    from p3b.eval.rollout import rollout, rollout_batch
    r = rollout(_Raiser(), _fake_ds(), 0, 1, 1)
    assert r.failed_cycle == 1 and r.flags["projection_linalg_error"] == 1 and r.flags["any_defect"] == 1
    rb = rollout_batch(_Raiser(), _fake_ds(), [0], 1, 1)[0]
    assert rb.failed_cycle == 1 and rb.flags["projection_linalg_error"] == 1 and rb.flags["any_defect"] >= 1


# ---- 4: the ladder at rollout only ----------------------------------------------------------------------------------
def test_the_ladder_config_has_no_kappa_fix_and_no_retrained_arms():
    from p3b import ladder
    from p3b.train.cells import Cell, cells
    full = ladder.config("S", list(H3A_LADDER), 2, 1e-3)
    assert full == {"fixes": list(H3A_LADDER), "h_steps": 4, "integrator": "discrete-gradient", "kappa": 1e-3}
    assert not hasattr(ladder, "RETRAINED") and not hasattr(ladder, "KAPPA_FACTOR")
    assert "ladder" not in Cell.__dataclass_fields__ and "ladder" not in inspect.signature(cells).parameters


def _load(path, name, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ladder_jobs_reevaluate_every_full_data_projected_cell_with_the_same_weights(monkeypatch):
    from p3b.train.cells import cells, job_name
    tj = _load("kaggle/train_jobs.py", "train_jobs", monkeypatch)
    lad = {KEY: ["halve h"]}
    cs = cells()
    names = {j["name"] for j in tj.build_jobs(cs, kit_slug="o/kit")["jobs"]}
    rev = tj.ladder_jobs(cs, lad)
    want = [c for c in cs if (c.system, c.material, c.size) == ("A", "MOF-303", "full")
            and (c.arm in ("S", "S-M", "S-Pi", "S-L") or c.evaluate_also)]
    assert len(rev) == 2 * len(want)
    for j in rev:
        cell, set_name = j["commands"][0][2], j["commands"][0][3]
        assert j["commands"][0][1] == "--evaluate" and set_name in ("validation", "long_validation")
        assert j["expect"] == [f"{cell}_{set_name}_x1.json"] and set(j["depends_on"]) <= names
        assert "-x" not in cell and len(j["name"]) <= 50
    assert tj.ladder_jobs(cs, {}) == []


def test_h6_search_uses_the_ladder_at_rollout():
    from p3b import h6
    from p3b.train.cells import job_name
    cell, lad = h6.search_cell("S", 1, {"h_steps": 2, "kappa": 1.0, "ladder": list(H3A_LADDER)})
    assert job_name(cell) == "p3b-s-a-m303-full-s1" and lad["h_steps"] == 4 and lad["integrator"] == "discrete-gradient"
    cell, lad = h6.search_cell("U", 0, {"h_steps": 2, "kappa": 1.0, "ladder": list(H3A_LADDER)})
    assert lad["h_steps"] == 2 and lad["integrator"] == "rk4"


def test_the_analysis_reads_only_rows_under_the_records_fixes(tmp_path):
    from p3b.stats.analysis import load_results
    meta = {"system": "A", "material": "MOF-303", "size": "full", "seed": 0}
    for n, fixes, e in (("a.json", [], 0.1), ("b.json", ["halve h"], 0.2)):
        rows = [{"arm": "S", "set": "validation", "seed": 0, "trajectory": 0, "e": [e], "eps": [e],
                 "ladder": {"fixes": fixes}},
                {"arm": "U", "set": "validation", "seed": 0, "trajectory": 0, "e": [0.3], "eps": [0.3],
                 "ladder": {"fixes": []}}]
        (tmp_path / n).write_text(json.dumps({"meta": meta, "rows": rows}))
    (tmp_path / "h3a_gate.json").write_text(json.dumps({KEY: {"record": "pass", "fixes": ["halve h"]}}))
    rows = load_results(str(tmp_path))["rows"]
    assert rows[(KEY, "full", "S", "validation")][0][0]["e"] == [0.2]


def test_the_budget_prices_the_ladder_reevaluation_in_session_hours():
    spec = importlib.util.spec_from_file_location("budget", os.path.join(ROOT, "scripts", "budget.py"))
    budget = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(budget)
    t = budget.load_inputs(os.path.join(ROOT, "results"))
    n = budget.need(t, 8000, 2, 4)
    assert "ladder_contingency" not in n
    lr = n["ladder_reevaluation"]
    assert set(lr["levels"]) == {1, 2} and lr["levels"][2] > lr["levels"][1] > 0
    assert lr["test_sets"] > 0 and lr["session_hours"] > lr["levels"][1]
    assert all("ladder" not in b for b in n["blocks"])


# ---- 5: an absolute floor in the projection's convergence test ----------------------------------------------------
def test_balance_project_converges_near_a_zero_target_with_the_physical_scale():
    from p3b.latent.integrate import balance_project
    cons = lambda x: x.sum(-1, keepdim=True)  # noqa: E731
    z = torch.full((1, 3), 1e-13, dtype=F64)                               # |c - 0| = 3e-13
    _, info = balance_project(z, cons, torch.zeros(1, 1, dtype=F64), iters=0)
    assert not info["converged"].all()                                      # relative test alone: never
    _, info = balance_project(z, cons, torch.zeros(1, 1, dtype=F64), iters=0, scale=torch.ones(1, 1, dtype=F64))
    assert info["converged"].all()                                          # 3e-13 <= 1e-12 x 1
    big = torch.full((1, 1), 1e10, dtype=F64)
    z2 = torch.full((1, 3), 1e10 / 3 + 0.1, dtype=F64)                     # |c - target| = 0.3 > 1e-12 x 1e10
    _, a = balance_project(z2, cons, big, iters=0)
    _, b = balance_project(z2, cons, big, iters=0, scale=torch.ones(1, 1, dtype=F64))
    assert bool(a["converged"]) == bool(b["converged"]) is False


def test_arm_step_passes_the_physical_scale_to_the_projection(monkeypatch):
    from p3b.train import trainer
    seen = []

    def spy(*a, **k):
        seen.append(k.get("scale"))
        z = a[1]
        return z, {"projection_converged": torch.ones(z.shape[0], dtype=torch.bool)}
    monkeypatch.setattr(trainer, "structured_step", spy)
    arm = trainer.Arm("S", None, None, None, SimpleNamespace(evaluate=lambda *a, **k: {}))
    sc = torch.tensor([[2.0, 3.0]], dtype=F64)
    arm.step(torch.zeros(1, 2, dtype=F64), None, None, torch.ones(1, 1, dtype=F64), 2, phys_scale=sc)
    assert len(seen) == 2 and all(torch.equal(s, sc) for s in seen)


def test_rollouts_hand_the_violation_normalisers_to_a_projected_arm(tmp_path, monkeypatch):
    from p3b.eval.rollout import rollout_batch
    from p3b.eval.violations import normalisers
    from p3b.generate import generate_trajectory
    from p3b.latent.data import Standardiser, load_set
    from p3b.train import trainer
    pt = dict(RH_ads=0.40, T_ads=303.15, T_des=353.15, v=0.10, alpha=0.8, beta=0.6, index=0, n_cycles=1)
    p = tmp_path / "A.npz"
    assert generate_trajectory("A", pt, "MOF-303", N_z=32, N_c=8, path=p, n_snap=40).ok
    ds = load_set([p])
    seen = []

    def spy(*a, **k):
        seen.append(k.get("scale"))
        z = a[1]
        return z, {"projection_converged": torch.ones(z.shape[0], dtype=torch.bool)}
    monkeypatch.setattr(trainer, "structured_step", spy)
    ident = SimpleNamespace(encode=lambda x: x, decode=lambda z: z)
    std = Standardiser.fit(ds.X, 8, 3, 2, features=ds.features)
    arm = trainer.Arm("S", None, ident, std, SimpleNamespace(evaluate=lambda *a, **k: {}))
    rollout_batch(arm, ds, [0], 1, 1)
    norm = normalisers(ds)
    want = torch.stack([norm["energy_scale"][0, 0], norm["feed_water"][0, 0]])
    assert seen and torch.allclose(seen[0][0], want)                       # (E, N) in the projection's order


# ---- 7: the redo revision keeps phase 0 ----------------------------------------------------------------------------
def test_the_redo_revision_does_not_change_phase_0(monkeypatch):
    from p3b.pilot import pieces
    from p3b.pilot.pieces import LR_ARMS, restrict, stage_sha
    s = {"d": {KEY: 24}, "K": {KEY: 4}, "tau_S": {KEY: 1e-4}, "decoder": {KEY: "mlp"},
         "lr": {a: 1e-3 for a in LR_ARMS}, "iterations": 3000}
    pj = _load("kaggle/pilot_jobs.py", "pilot_jobs", monkeypatch)
    before = [stage_sha(restrict(s, n)) for n in range(3)]
    names0 = [j["name"] for j in pj.phase_jobs(0)["jobs"]]
    names1 = [j["name"] for j in pj.phase_jobs(1, s)["jobs"]]
    monkeypatch.setattr(pieces, "PILOT_REVISION", "r5-h4")
    after = [stage_sha(restrict(s, n)) for n in range(3)]
    assert after[0] == before[0] and after[1] != before[1] and after[2] != before[2]
    assert pieces.revision_of({}) == "r5" and pieces.revision_of(restrict(s, 1)) == "r5-h4"
    assert [j["name"] for j in pj.phase_jobs(0)["jobs"]] == names0
    assert not set(j["name"] for j in pj.phase_jobs(1, s)["jobs"]) & set(names1)


# ---- 8: the s_ piece records the defect flags --------------------------------------------------------------------
def test_the_s_piece_value_records_the_defect_flags_and_the_collector_checks_them(tmp_path):
    from p3b.eval.rollout import DEFECT_FLAGS
    from p3b.pilot import collect, pieces
    from p3b.pilot.pieces import LR_ARMS
    v = pieces.s_value({"h": {2: {"viol_rate": 0.0, "stiff_ok": True}}, "defects_per_step": {2: [0.0]}}, [1.0],
                       10, {"skipped": 0, "skipped_grad": 0})
    assert v["defect_flags"] == list(DEFECT_FLAGS) and v["h_check"] == {"2": {"viol_rate": 0.0, "stiff_ok": True}}
    s3 = {"d": {KEY: 24}, "lr": {a: 1e-3 for a in LR_ARMS}, "iterations": 3000}
    old = dict(v, defect_flags=["rank_deficient", "kappa_binds"])
    pieces._write(tmp_path, f"s_{KEY}.json", old, stage=s3)
    with pytest.raises(RuntimeError, match="defect flags"):
        collect.stage(3, tmp_path, s3, keys=(KEY,))
    missing = {k: x for k, x in v.items() if k != "defect_flags"}
    pieces._write(tmp_path / "m", f"s_{KEY}.json", missing, stage=s3)
    with pytest.raises(RuntimeError, match="defect flags"):
        collect.stage(3, tmp_path / "m", s3, keys=(KEY,))
    pieces._write(tmp_path / "ok", f"s_{KEY}.json", v, stage=s3)
    assert collect.stage(3, tmp_path / "ok", s3, keys=(KEY,))["h_steps"] == {KEY: 2}


# ---- 9: projection_converged means every substep converged -----------------------------------------------------
def test_projection_converged_is_the_and_over_substeps(monkeypatch):
    from p3b.train import trainer
    infos = iter([torch.tensor([True, False, True]), torch.tensor([True, True, False])])

    def spy(*a, **k):
        z = a[1]
        return z, {"projection_converged": next(infos)}
    monkeypatch.setattr(trainer, "structured_step", spy)
    arm = trainer.Arm("S", None, None, None, SimpleNamespace(evaluate=lambda *a, **k: {}))
    _, info = arm.step(torch.zeros(3, 2, dtype=F64), None, None, torch.ones(3, 1, dtype=F64), 2)
    assert info["projection_converged"].tolist() == [True, False, False]
    assert info["projection_unconverged"].tolist() == [False, True, True]


def test_rows_record_their_scored_intervals(tmp_path):
    from torch import nn

    from p3b.eval.evaluate import evaluate
    from p3b.generate import generate_trajectory
    from p3b.latent.data import Standardiser, load_set
    from p3b.latent.functionals import LatentFunctionals
    from p3b.train.cells import _physics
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
    phys = _physics("A", "MOF-303", ds)
    std = Standardiser.fit(ds.X, 8, 3, 2, features=ds.features)
    lf = LatentFunctionals(Identity().decode, std, phys, "A", 8)
    r = evaluate(Arm("U", Still(), Identity(), std, lf), ds, phys, 1, 1, {"N": 1e-9, "E": 1e-9}, 1e-9, 0)[0]
    assert r["scored_intervals"] == r["n_intervals"] == 40
