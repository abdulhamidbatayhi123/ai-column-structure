"""The pilot's rules (PREREG Section 10; Plan 4, Task 1). Each takes pilot quantities and returns
only the chosen value, so the blinded script (scripts/pilot_rules.py) never needs to print an error
value by arm. A rule with no admissible value returns None (or "demoted"), never a silent default.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st

LR_GRID = (3e-4, 1e-3, 3e-3)
LR_FALLBACK = min(LR_GRID)    # R8 (freeze_decisions 1f part 2): no admissible rate -> the smallest rate, "lr_failed"
IMPROVEMENT = 0.02            # per 1,000 iterations
H_RATE = 1e-4                 # S's entropy-violation rate (fraction of snapshot intervals)
DEFECT_CAP = 1e-3
DEFECT_FLOOR = 1e-4           # R7, author's decision 2: the bound is never below the entropy and balance limits
K_TOL = 0.01
H_FALLBACK = 4                # R7: no h of {2, 4} passes for a key -> 4 steps per interval ("h_failed")
K_FALLBACK = 8                # R7: no K reproduces C within 1 % -> K = 8 ("K_failed")
POSITIVE_CONTROL_WORDS = ("SUPPORTED", "SMALL")   # R7 (author's decision 6): else the pilot stops
POWER = 0.8


def choose_lr(losses: dict) -> dict:
    """{arm: {lr: validation rollout loss over one cycle after 2,000 iterations}} -> {arm: lr};
    the smallest loss, ties to the smaller learning rate; None if no run finished."""
    out = {}
    for arm, by_lr in losses.items():
        ok = {lr: v for lr, v in by_lr.items() if v == v and math.isfinite(v)}
        out[arm] = min(sorted(ok), key=lambda lr: ok[lr]) if ok else None
    return out


def lr_with_fallback(losses: dict) -> tuple:
    """choose_lr, then R8's arm-uniform fallback: an arm with no admissible rate (every run had more than 5 % skipped
    iterations or a failed validation rollout, so no finite loss) takes LR_FALLBACK, the smallest rate of the grid, and
    is listed. The fallback uses no loss and no count. Returns ({arm: lr}, sorted list of lr_failed arms)."""
    lr = choose_lr(losses)
    failed = sorted(arm for arm, v in lr.items() if v is None)
    return {arm: (LR_FALLBACK if v is None else v) for arm, v in lr.items()}, failed


def choose_iterations_excluding(curves: dict, lr_failed) -> int | None:
    """choose_iterations over the arms not listed as lr_failed (R8: such an arm takes no part in the iteration rule;
    its curve is reported as failure counts only). For every other arm the rule is unchanged."""
    return choose_iterations({a: c for a, c in curves.items() if a not in set(lr_failed or ())})


def choose_iterations(curves: dict):
    """{arm: [(iteration, pooled validation loss), ...] every 1,000} -> the smallest checkpoint at
    which every arm improved by less than 2 % over the previous 1,000 iterations; None if none."""
    checkpoints = sorted({i for c in curves.values() for i, _ in c})
    for i in checkpoints:
        ok = True
        for c in curves.values():
            d = dict(c)
            if i not in d or (i - 1000) not in d:
                ok = False
                break
            prev, now = d[i - 1000], d[i]
            if not (prev > 0 and (prev - now) / prev < IMPROVEMENT):
                ok = False
                break
        if ok:
            return i
    return None


def pilot_key(system: str, material) -> str:
    """The one key of per-system, per-material pilot values: "A_MOF-303", "A_Al-fumarate", "B"."""
    return system if material is None else f"{system}_{material}"


def choose_h_steps(viol_rates: dict, stiff_ok: dict):
    """h as RK4 steps per snapshot interval (the grid is {2, 4}, p3b.pilot.pieces.H_STEPS_GRID): the largest h,
    i.e. the fewest steps, at which S's entropy-violation rate is below 1e-4 of snapshot intervals and the
    near-dry stiffness check passes; a failed rollout sets the rate to 1 (runs.h_check), so no rollout may fail.
    None if none passes."""
    ok = [k for k in viol_rates if viol_rates[k] < H_RATE and stiff_ok.get(k, False)]
    return min(ok) if ok else None


def iterations_ulong_at(iterations: int, wall_by_h: dict, h_steps: int) -> int:
    """U-long's iterations from the wall-clock measured at the chosen h ({str(h): {arm: s per iteration}}; R5).
    ValueError if the chosen h was not measured or S's or U's timing there failed (T12 M4)."""
    w = wall_by_h.get(str(int(h_steps)))
    if w is None or not all(isinstance(w.get(a), (int, float)) for a in ("S", "U")):
        raise ValueError(f"no usable S and U wall-clock at h = {h_steps}: {w}")
    return iterations_ulong(iterations, w)


def redo_needed(h_steps: dict, provisional: int) -> list:
    """The keys whose chosen h differs from the provisional h the pilot trained at before choosing it: for them
    phases 1 to 3 are redone at the chosen h (PREREG 10; T12 M2). A key with no passing h runs at H_FALLBACK (R7)
    and is passed here with that value; a None is not listed."""
    return [k for k, h in h_steps.items() if h is not None and int(h) != int(provisional)]


def iterations_ulong(iterations: int, wall_per_iter: dict) -> int:
    """U-long: U trained for the iterations that fit S's measured wall-clock (PREREG Section 3)."""
    return int(round(iterations * wall_per_iter["S"] / wall_per_iter["U"]))


def tau_S_from(ref_production, floor: float) -> float:
    """tau_S: 10 x the 99.9th percentile of the negative VALUES of the reference's model-style production
    rates, i.e. the magnitudes of the intervals with negative production only (the rule since 2026-11-09;
    tau_ref instead takes the percentile of max(0, -x) over all intervals; see thresholds), but at least
    `floor` (R4: the floor tau_ref has, 10 x rtol x the median entropy turnover rate), so tau_S is never
    exactly 0. Needed alone before S is trained (the pilot's h check)."""
    prod = np.asarray(ref_production, dtype=float)
    if prod.size == 0:
        raise ValueError("tau_S needs the reference production rates; none given")
    neg = -prod[prod < 0]
    return max(10.0 * float(np.percentile(neg, 99.9)) if neg.size else 0.0, float(floor))


def thresholds(floors: dict, ref_production, g2, defects_per_step, tau_ref: float, tau_floor: float) -> dict:
    """Per system and material: violation thresholds (10 x the reference floors), tau_S, kappa (1e-3 x
    the median |P grad S|^2), the projection-defect bound (10 x the pilot's 99.9th percentile, over
    trajectories, of the share of snapshot intervals with a defect, an interval counting once if any defect flag
    is set in it, at the chosen h, at least 1e-4 and at most 1e-3; PREREG 10, R7) and tau_ref (from the reference
    gate, passed through). defects_per_step holds those per-trajectory shares (p3b.pilot.runs.h_check); the name is kept for
    the callers and the collected pilot files, though the unit is the snapshot interval, not the RK4 step.

    tau_S is a noise floor independent of the arm under test: 10 x the 99.9th percentile of the
    negative values of the production rate computed with the model-style functionals on the pilot's
    stored reference data, whose production is non-negative by proof (any negative value is the
    quadrature and storage noise every arm also sees). Calibrating on S itself would make S's
    entropy check tautological and circular with h (plan 4 review)."""
    out = {f"violation_{k}": 10.0 * v for k, v in floors.items()}
    out["tau_S"] = tau_S_from(ref_production, tau_floor)
    out["kappa"] = 1e-3 * float(np.median(np.asarray(g2, dtype=float)))
    shares = np.asarray(defects_per_step, float)
    shares = np.where(np.isnan(shares), 1.0, shares)    # a failed pilot rollout: share 1 (author's decision B, R7)
    out["defect_bound"] = min(max(10.0 * float(np.percentile(shares, 99.9)), DEFECT_FLOOR), DEFECT_CAP)
    out["tau_ref"] = float(tau_ref)
    return out


TAU_BOOT_DRAWS = 2000          # PREREG 6, the tau_S sensitivity (R4): resamples of the pilot trajectories
TAU_BOOT_LEVEL = 0.90          # the interval's level (not stated in PREREG 6; the study's intervals are 90 %)


def tau_S_alt_from(ref_production, floor: float) -> float:
    """The "negative part" reading of tau_S (PREREG 6, R4): 10 x the 99.9th percentile of max(0, -x) over all
    intervals of the reference's model-style production rates, floored as tau_S is."""
    prod = np.asarray(ref_production, dtype=float)
    return max(10.0 * float(np.percentile(np.maximum(0.0, -prod), 99.9)), float(floor))


def tau_S_sensitivity(ref_production, floor: float, n_traj: int, draws: int = TAU_BOOT_DRAWS, seed: int = 0) -> dict:
    """PREREG 6, the tau_S sensitivity (R4): the alternative reading tau_S_alt and a bootstrap interval of the pilot
    tau_S over the pilot trajectories (`draws` resamples of trajectories with replacement, numpy default_rng(seed),
    the TAU_BOOT_LEVEL percentile interval of tau_S_from). The production rates are those of runs.reference_noise:
    the n_traj long pilot trajectories' intervals in order, equally many per trajectory; otherwise
    {"not computable": reason}."""
    prod = np.asarray(ref_production, dtype=float)
    if n_traj < 1 or prod.size % n_traj:
        return {"not computable": f"{prod.size} production rates do not split into {n_traj} equal trajectories"}
    per = prod.reshape(n_traj, -1)
    rng = np.random.default_rng(seed)
    boot = [tau_S_from(per[rng.integers(0, n_traj, n_traj)].ravel(), floor) for _ in range(draws)]
    a = (1.0 - TAU_BOOT_LEVEL) / 2
    lo, hi = np.percentile(boot, [100 * a, 100 * (1 - a)])
    return {"tau_S_alt": tau_S_alt_from(prod, floor), "tau_S_boot90": [float(lo), float(hi)], "draws": int(draws),
            "n_traj": int(n_traj)}


def choose_K(eps_by_K: dict):
    """The smallest K in {1, 2, 4, 8} at which C+L with unit multipliers reproduces C's epsilon_W
    within 1 %; None if none does."""
    ok = [K for K in sorted(eps_by_K) if eps_by_K[K] <= K_TOL]
    return ok[0] if ok else None


def _upper80(s: float, df: int) -> float:
    return s * math.sqrt(df / st.chi2.ppf(0.2, df))


def upper80_sd(values) -> tuple:
    """values (n_traj, n_seed) of the log error ratio -> the upper 80 % confidence bounds of the
    trajectory SD (of the seed-averaged values, df n_traj - 1) and of the seed SD (pooled within
    trajectories, df n_traj (n_seed - 1))."""
    v = np.asarray(values, dtype=float)
    n_t, n_s = v.shape
    if n_s < 2:
        raise ValueError("the seed SD needs at least two seeds per trajectory")
    s_traj = float(v.mean(axis=1).std(ddof=1))
    s_seed = float(np.sqrt(v.var(axis=1, ddof=1).mean())) if n_s > 1 else 0.0
    return _upper80(s_traj, n_t - 1), (_upper80(s_seed, n_t * (n_s - 1)) if n_s > 1 else 0.0)


def h4_margin(power_by_m: dict):
    """The smallest margin in {1.10, ..., 1.20} reaching power 0.8 at the Holm worst case; else
    "demoted" (H4 becomes secondary)."""
    ok = [m for m in sorted(power_by_m) if power_by_m[m] >= POWER and m <= 1.20 + 1e-12]
    return ok[0] if ok else "demoted"
