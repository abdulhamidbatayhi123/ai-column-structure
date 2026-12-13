"""Evaluation of one trained arm on one test set, and the results file (Plan 3, Task 8).

Per trajectory (and the seed it was trained with): e_k per cycle (physical-field nRMSE), epsilon_k
on W_k (A) or Q_k (B) with the same quadrature for model and reference, the failure cycle with
capping at 0.5, the violation counts (water, energy: normalised residual above 10 x the reference
floor; entropy: production per second below -tau_S) and the intervals with either balance violated, each counted
once (balance_violation_intervals, H3a's balance limit; R7), the tau_S sensitivity (R4: entropy_rate_min, the
smallest production per second, and violations_S_alt, the count at the "negative part" reading tau_S_alt when
given), the projected arms' defect flags, and CPU
time; RH_ads and RH_step (A's design point and its isotherm's step RH at T_ads; R6 item 13) and the balance drift of H3b (balance_drift_50, the sum of absolute
per-step residuals, its signed sum balance_drift_50_signed, and the cycle used, balance_drift_cycle; R6 items 7 and 21,
row_drift). The floors and tau_S are pilot values (PREREG 10), passed in.
"""
from __future__ import annotations

import json
import os

import torch

from p3b._paper1 import PAPER1_SHA256
from p3b.latent.data import layout  # noqa: E402
from p3b.eval.metrics import apply_failure, cycle_errors, relative_error, release
from p3b.eval import rollout as ro
from p3b.eval.violations import (FACTOR, balance_violation_intervals, cycle_drift, drift_cycle, normalisers,
                                  trapezoid_residuals, violation_counts)
from p3b.latent.metrics import field_nrmse
from p3b.provenance import git_commit


def row_drift(res: dict, norm: dict, j: int, ns: int, ds, n_stored: int) -> tuple:
    """(balance_drift_50, balance_drift_50_signed, balance_drift_cycle) of trajectory j (R6 items 7 and 21): the
    water residual over the feed water (A) or the energy residual over the energy normaliser (B), its absolute
    per-step values summed over the drift cycle (and the signed sum, stored and not used; violations.drift_cycle of
    the stored cycle count: 50, or the H1 cycle of the contingency); the values are None where the residuals do not
    cover that cycle (a failed arm, a round trip with no step), the cycle None where it is not stored."""
    c = drift_cycle(n_stored)
    if c is None:
        return None, None, None
    if ds.system == "A":
        r, scale = res.get("N"), norm["feed_water"]
    else:
        r, scale = res.get("E"), norm["energy_scale"]
    if r is None or scale.shape[1] < c:
        return None, None, c
    return cycle_drift(r, scale[j, c - 1], ns, c), cycle_drift(r, scale[j, c - 1], ns, c, absolute=False), c


def _rh(ds, j) -> dict:
    """{"RH_ads", "RH_step"} of trajectory j (R6 item 13): its design point's RH_ads and the step RH of its material's
    isotherm at its T_ads (p3b.materials.step_rh); both None for system B."""
    if ds.system != "A":
        return {"RH_ads": None, "RH_step": None}
    from p3b.materials import step_rh
    pt = ds.meta[j]["point"]
    return {"RH_ads": float(pt["RH_ads"]), "RH_step": step_rh(ds.meta[j]["material"], float(pt["T_ads"]))}


def entropy_sensitivity(res_S, dt, tau_S_alt) -> tuple:
    """(entropy_rate_min, violations_S_alt) of one trajectory (PREREG 6, the tau_S sensitivity, R4): the smallest
    entropy residual rate (production per second, r_S / dt) over its intervals, and the intervals below -tau_S_alt
    (the "negative part" reading of tau_S); None where there are no residuals, the count None without tau_S_alt."""
    if res_S is None or len(res_S) == 0:
        return None, None
    rate = res_S / dt
    fin = rate[torch.isfinite(rate)]
    m = float(fin.min()) if len(fin) else None
    return m, (None if tau_S_alt is None else int((rate < -float(tau_S_alt)).sum()))


def evaluate(arm, ds, phys, n_cycles: int, h_steps: int, floors: dict, tau_S: float, seed: int,
             results: list | None = None, tau_S_alt: float | None = None) -> list:
    """One row per test trajectory. Violations: latent arms by their own RK4 stages (they need
    LatentFunctionals, else ValueError); the FNO by the trapezoid on its own snapshots
    (violations_method says which); None where not computed, never a silent 0. `results`: precomputed
    RolloutResults, one per trajectory of ds, scored instead of rolling the arm out (the decoder-only
    floor of p3b.eval.floor uses it, so floors and arms share this code)."""
    A = ds.system == "A"
    if arm.kind != "FNO" and arm.lf is None:
        raise ValueError("a latent arm needs its LatentFunctionals (lf) for the violation counts")
    n_ch, n_out = layout(ds.system)
    rhoc = None if A else phys.rhoc
    norm = normalisers(ds)
    ns = ds.X.shape[2]
    rows = []
    if results is None:
        results = ro.rollouts(arm, ds, n_cycles, h_steps, track=arm.lf is not None)   # batched (PREREG 5)
    for j, r in enumerate(results):
        ref = ds.X[j, :n_cycles]
        pred = torch.where(torch.isfinite(r.X), r.X, ref)              # failed snapshots: capped below
        e = cycle_errors(pred, ref, phys, ds.n_cells)
        nc = ds.n_cells
        e_fields = []
        for k in range(n_cycles):
            P_ = phys.physical_fields(pred[k][:, :nc * n_ch].reshape(-1, nc, n_ch)).reshape(ns, -1)
            T_ = phys.physical_fields(ref[k][:, :nc * n_ch].reshape(-1, nc, n_ch)).reshape(ns, -1)
            e_fields.append([float(v) for v in field_nrmse(P_, T_, nc, n_ch, per_field=True)])
        raw, t = ds.raw_inputs[j, :n_cycles], ds.t[j, :n_cycles]
        W_p = release(pred[..., -n_out:], raw, t, ds.system, rhoc)
        W_r = release(ref[..., -n_out:], raw, t, ds.system, rhoc)
        eps_raw = relative_error(W_p, W_r)
        e_c, eps_c, failed = apply_failure(e, eps_raw, r.finite)
        viol, method, n_balance, s_min, s_alt = {"N": None, "E": None, "S": None}, None, None, None, None
        n_scored = 0                                   # intervals with residuals (a failed rollout: those before it)
        res = r.residuals
        t_flat = t.reshape(-1)
        if arm.kind == "FNO" and r.failed_cycle is None:
            X_flat = pred.reshape(-1, pred.shape[-1])
            res = trapezoid_residuals(X_flat, raw.reshape(X_flat.shape[0], -1), t_flat, phys, ds.system, nc)
            method = "trapezoid on own snapshots"
        elif res:
            method = "RK4 stages"
        if res:
            n_int = n_scored = len(res["E"])
            cyc = torch.arange(n_int) // ns
            dt = torch.cat([t_flat[1:] - t_flat[:-1], (t_flat[-1:] - t_flat[-2:-1])])[:n_int]
            res_j = {k: v for k, v in res.items() if A or k != "N"}
            norm_j = {"feed_water": norm["feed_water"][j, cyc] if A else None,
                      "energy_scale": norm["energy_scale"][j, cyc]}
            floors_j = floors if A else {**floors, "N": None}
            viol = violation_counts(res_j, norm_j, floors_j, tau_S, dt)
            n_balance = balance_violation_intervals(res_j, norm_j, floors_j)       # H3a's balance limit (R7)
            s_min, s_alt = entropy_sensitivity(res["S"], dt, tau_S_alt)            # the tau_S sensitivity (R4)
        drift, drift_s, drift_c = row_drift(res or {}, norm, j, ns, ds, ds.X.shape[1])
        rows.append({"trajectory": j, "seed": int(seed), **_rh(ds, j), "balance_drift_50": drift, "balance_drift_50_signed": drift_s,
                     "balance_drift_cycle": drift_c, "e": [float(x) for x in e_c],
                     "eps": [float(x) for x in eps_c], "failed_cycle": failed, "violations": viol,
                     "violations_method": method, "balance_violation_intervals": n_balance,
                     "entropy_rate_min": s_min, "violations_S_alt": s_alt,
                     "flags": {k: int(v) for k, v in r.flags.items()},
                     "cpu_s": float(r.cpu_s), "e_fields": e_fields, "failure_reason": r.error,
                     "n_intervals": int(n_cycles * ns), "scored_intervals": int(n_scored),
                     "e_uncapped": [float(x) for x in e], "eps_uncapped": [float(x) for x in eps_raw],
                     "W_pred": [float(x) for x in W_p], "W_ref": [float(x) for x in W_r],
                     "W_ref_exact": [float(x) for x in ds.W_ref[j, :n_cycles]]})
    return rows


def write_results(path, rows: list, meta: dict) -> None:
    """Rows plus metadata (commit, Paper 1 hashes, and whatever the caller adds: arm, system,
    material, parameter counts, pilot values), written atomically."""
    from p3b.numerics import cpu_record                # T13 (captain B3): the CPU of every training/evaluation record
    meta = dict(meta, commit=meta.get("commit", git_commit()), paper1_sha256=dict(PAPER1_SHA256),
                cpu=meta.get("cpu") or cpu_record())
    path = os.fspath(path)
    tmp = path + ".partial"
    with open(tmp, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    os.replace(tmp, path)


def evaluate_files(files_by_arm: dict, ds, phys, n_cycles: int, seed: int, floors: dict | None = None,
                   tau_S: float | None = None, tau_S_alt: float | None = None) -> list:
    """Score stored solver-arm files (C, MUSCL-C, C+L; one file per test trajectory, in the order of
    ds; None for a run that failed in cycle 1, and a file holding only cycles 1..k-1 for one that
    failed in cycle k, capped from cycle k on as PREREG 5 says) against the reference with the same
    metrics as `evaluate`; violations by the trapezoid on the arm's own snapshots, counted when the
    pilot floors and tau_S are given (None otherwise); the normalised residuals are kept either way.
    Both cover only the intervals inside the arm's own stored cycles (violations_intervals of them):
    the reference padding a partial run is never counted, and a run with no stored cycle has None."""
    from p3b.latent.data import load_set
    A = ds.system == "A"
    n_ch, n_out = layout(ds.system)
    rhoc = None if A else phys.rhoc
    norm = normalisers(ds)
    ns, nc = ds.X.shape[2], ds.n_cells
    rows = []
    for arm_name, paths in files_by_arm.items():
        for j, p in enumerate(paths):
            pred_all = torch.full_like(ds.X[j, :n_cycles], float("nan"))
            if p is not None:                             # None: the solver failed in cycle 1
                stored = load_set([p]).X[0, :n_cycles]
                # a run that failed in cycle k stores cycles 1..k-1: NaN from cycle k, capped from there
                pred_all[:stored.shape[0]] = stored
            ref = ds.X[j, :n_cycles]
            finite = torch.isfinite(pred_all).reshape(n_cycles, -1).all(-1)
            pred = torch.where(torch.isfinite(pred_all), pred_all, ref)
            e = cycle_errors(pred, ref, phys, nc)
            raw, t = ds.raw_inputs[j, :n_cycles], ds.t[j, :n_cycles]
            W_p = release(pred[..., -n_out:], raw, t, ds.system, rhoc)
            W_r = release(ref[..., -n_out:], raw, t, ds.system, rhoc)
            eps_raw = relative_error(W_p, W_r)
            e_c, eps_c, failed = apply_failure(e, eps_raw, finite)
            X_flat = pred.reshape(-1, pred.shape[-1])
            t_flat = t.reshape(-1)
            res = trapezoid_residuals(X_flat, raw.reshape(X_flat.shape[0], -1), t_flat, phys, ds.system, nc)
            # only the arm's own intervals: those inside its leading stored cycles (no splice into the
            # reference padding a partial run, no reference interval counted as the arm's)
            n_own = int(finite.long().cumprod(0).sum())
            n_int = max(n_own * ns - 1, 0)
            res = {q: r[:n_int] for q, r in res.items()}
            cyc = torch.arange(n_int) // ns
            dt = (t_flat[1:] - t_flat[:-1])[:n_int]
            viol = {"N": None, "E": None, "S": None}
            s_min, s_alt = entropy_sensitivity(res["S"], dt, tau_S_alt)            # the tau_S sensitivity (R4)
            if floors is not None and n_int > 0:
                viol = violation_counts(res, {"feed_water": norm["feed_water"][j, cyc] if A else None,
                                              "energy_scale": norm["energy_scale"][j, cyc]},
                                        floors if A else {**floors, "N": None}, tau_S, dt)
            drift, drift_s, drift_c = row_drift(res, norm, j, ns, ds, ds.X.shape[1])
            rows.append({"arm": arm_name, "trajectory": j, "seed": int(seed), **_rh(ds, j),
                         "balance_drift_50": drift, "balance_drift_50_signed": drift_s, "balance_drift_cycle": drift_c, "e": [float(x) for x in e_c],
                         "eps": [float(x) for x in eps_c], "failed_cycle": failed,
                         "violations": viol, "violations_method": "trapezoid on own snapshots",
                         "violations_intervals": n_int, "entropy_rate_min": s_min, "violations_S_alt": s_alt,
                         "residuals_normalised": {
                             "E": [float(x) for x in (res["E"] / norm["energy_scale"][j, cyc])],
                             **({"N": [float(x) for x in (res["N"] / norm["feed_water"][j, cyc])]} if A else {}),
                             "S_per_s": [float(x) for x in (res["S"] / dt)]},
                         "e_uncapped": [float(x) for x in e], "eps_uncapped": [float(x) for x in eps_raw],
                         "W_pred": [float(x) for x in W_p], "W_ref": [float(x) for x in W_r],
                         "W_ref_exact": [float(x) for x in ds.W_ref[j, :n_cycles]]})
    return rows
