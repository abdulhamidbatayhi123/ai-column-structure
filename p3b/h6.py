"""H6, design decisions: the cycle-optimisation regret of each arm (PREREG_P3B_draft.md Section 6, "H6",
lines 444-461; R6 item 12, line 554; scripts/budget.py prices the same jobs).

Per operating scenario (RH_ads, T_ads, v fixed; data/design/A_primary_scenarios.json, 8 points):
1. **search** (one job per arm and seed): the arm predicts W_CSS at every design of the 6 x 6 x 5 grid over
   (alpha, beta, T_des) in the training box, its productivity W_CSS/(t_A + t_D), and its argmax;
2. **reference** (one job per scenario, after the searches): the reference re-simulates every arm-seed
   optimum and the scenario's 20 scrambled-Sobol designs; the benchmark set is those 20 points plus the
   reference-evaluated optima of the five arms; regret r = 1 - ref_prod(arm optimum) / best ref_prod in
   the benchmark set;
3. **collect**: the eight scenario records into h6_regret.json (`write_regret`), whose top-level "regret"
   ({arm: {seed: [regret per scenario, index order]}}) is what p3b.stats.analysis reads.

Arms (L458): U, U+F and S (full data, 5 seeds, their trained dynamics and the seed's frozen autoencoder,
rolled out by p3b.eval.rollout), C at 32 cells (p3b.solvers.coarse.run_c; deterministic, seed 0) and C+L
(full data, 3 seeds; its implicit-Euler rollout at the pilot's K, p3b.train.cplusl).

The choices the PREREG leaves open are fixed in CHOICES (with the lines they rest on) and copied into every
output's meta.
"""
from __future__ import annotations

import functools
import glob
import itertools
import json
import math
import os

import numpy as np

from p3b.design import BOXES

MATERIAL = "MOF-303"
KEY = "A_MOF-303"                     # p3b.pilot.rules.pilot_key("A", "MOF-303")
DESIGN_KEYS = ("alpha", "beta", "T_des")
DESIGN_BOX = {k: tuple(BOXES["A"][k]) for k in DESIGN_KEYS}
SCENARIO_KEYS = ("RH_ads", "T_ads", "v")
GRID_SHAPE = (6, 6, 5)
N_SOBOL = 20
SOBOL_SEED = 310_200                  # + scenario index; the registered set seeds end at 310_108 (scripts/design_sets.py)
H6_ARMS = ("U", "U+F", "S", "C", "C+L")
H6_SEEDS = {"U": 5, "U+F": 5, "S": 5, "C": 1, "C+L": 3}
LATENT = ("U", "U+F", "S")
C_CELLS = 32
N_SNAP = 200
N_Z_REF = 2048

CHOICES = [
    "grid (L446 '6 x 6 x 5 grid inside the training box'): alpha, beta, T_des each on np.linspace over the closed "
    "training box of PREREG Section 2 (L184, L186; p3b.design.BOXES['A']), end points included: alpha 6 values in "
    "[0.5, 1.2], beta 6 in [0.5, 1.0], T_des 5 in [333, 363] K; designs ordered by itertools.product (alpha slowest)",
    "cycles (L445 'cyclic-steady-state productivity'; L663 the pilot sets the CSS cycle per system; compute_3B "
    "Section 2 and scripts/budget.py price H6 at that cycle count): every evaluator, each arm and the reference, "
    "runs n_cycles = the pilot's CSS cycle for A_MOF-303 (pilot_values.json 'css', the largest CSS cycle over the "
    "pilot trajectories) from the pre-wetted bed, and W_CSS is the W of the last cycle",
    "CSS in a learned rollout (L324 defines the CSS rule for the reference only): no detection rule is applied to an "
    "arm; its W_CSS is its W at cycle n_cycles. The reference's own CSS cycle (L324-325, p3b.gates.css_cycle) is "
    "recorded for every re-simulated design, with None where it was not reached by n_cycles (reported, not "
    "extended)",
    "W (L321 'from each arm's own outlet'): an arm's W is p3b.eval.metrics.release on its own outlet channels, the "
    "trapezoid with a left rectangle for the last interval, as p3b/eval/evaluate.py scores every arm; the reference's "
    "W is from its exact cumulative ports (p3b.gates.cycle_release, the W of the CSS rule, L324-325)",
    "productivity (L445): W_CSS / (t_A + t_D), with t_A = alpha t_st and t_D = beta alpha t_st (L150-151) from the "
    "design's schedule (p3b.simulate_a.cycle_schedule), the same for arm and reference; units mol m^-2 s^-1",
    "argmax: the first design in grid order among the largest finite predicted productivities; designs whose "
    "prediction is non-finite (a failed rollout or solve) are skipped; an arm whose search ran and found no finite "
    "design has no optimum and the maximal regret 1 (flagged no_finite_design; the author's decision M7 of the R6 "
    "review); a failed reference run at an existing optimum has no regret (None, NOT TESTABLE in the analysis)",
    "Sobol (L447-448 'a 20-point Sobol design per scenario'): scipy.stats.qmc.Sobol(d=3, scramble=True, "
    "seed=310200 + scenario index), the first 20 of 32 points mapped onto the same box (the convention of "
    "p3b.design.make_set); one design per scenario",
    "benchmark (L449-451): the 20 Sobol points plus the reference-evaluated optimum of every arm and seed (19 = "
    "5 + 5 + 5 + 1 + 1 x 3); identical designs are re-simulated once and enter once per arm-seed; the best is the "
    "largest finite reference productivity; a design the reference fails on enters with None",
    "C+L (L278-285): C at 32 cells with the trained multipliers, rolled out from the pre-wetted bed by its own "
    "implicit-Euler steps at the pilot's K (p3b.train.cplusl.rollout_cplusl_each), the integrator it was trained "
    "and evaluated with; its W from its own outlet as for every arm",
    "C (L458 'C (32 cells)'): p3b.solvers.coarse.run_c at 32 cells, mapped to 128 cells by the primary minmod "
    "reconstruction; seed 0 only (deterministic; R6 item 2 pairs it with every seed)",
    "missing arm-seed (L449-451 'never removed'): a search file that was never produced is listed in the "
    "scenario's 'missing' and its regret is absent (None in the analysis lists); the benchmark is formed from the "
    "optima that exist (a deviation, reported)",
]


# ---- designs ---------------------------------------------------------------------------------------------
def design_grid() -> list:
    """The 180 designs {alpha, beta, T_des} of L446, in itertools.product order (alpha slowest)."""
    axes = [np.linspace(*DESIGN_BOX[k], n) for k, n in zip(DESIGN_KEYS, GRID_SHAPE)]
    return [{k: float(x) for k, x in zip(DESIGN_KEYS, row)} for row in itertools.product(*axes)]


def sobol_designs(scenario_index: int, n: int = N_SOBOL, seed: int = SOBOL_SEED) -> list:
    """The scenario's scrambled-Sobol designs: the first n of 2^m points (seed + scenario index), on the box."""
    from scipy.stats import qmc
    m = max(0, math.ceil(math.log2(n)))
    u = qmc.Sobol(d=len(DESIGN_KEYS), scramble=True, seed=seed + int(scenario_index)).random_base2(m)[:n]
    lo = np.array([DESIGN_BOX[k][0] for k in DESIGN_KEYS])
    hi = np.array([DESIGN_BOX[k][1] for k in DESIGN_KEYS])
    return [{k: float(x) for k, x in zip(DESIGN_KEYS, row)} for row in lo + u * (hi - lo)]


def load_scenarios(path: str | None = None) -> list:
    """The eight registered operating points (data/design/A_primary_scenarios.json)."""
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "design",
                                "A_primary_scenarios.json")
    with open(path) as f:
        return json.load(f)["points"]


def design_point(scenario: dict, design: dict, n_cycles: int) -> dict:
    """A full cycle point: the scenario's (RH_ads, T_ads, v), the design's (alpha, beta, T_des), n_cycles."""
    p = {k: float(scenario[k]) for k in SCENARIO_KEYS}
    p.update({k: float(design[k]) for k in DESIGN_KEYS})
    p.update(n_cycles=int(n_cycles), index=int(scenario.get("index", 0)))
    return p


@functools.lru_cache(maxsize=8)
def _isotherm(material: str):
    from p3b import materials as mat
    return mat.load_isotherm(material)


@functools.lru_cache(maxsize=4096)
def _schedule(material: str, *vals) -> tuple:
    from p3b import materials as mat
    from p3b.simulate_a import cycle_schedule
    point = dict(zip(SCENARIO_KEYS + DESIGN_KEYS, vals))
    return tuple(cycle_schedule(point, _isotherm(material), mat.bed_physics(point["v"], point["T_ads"])))


def schedule(point: dict, material: str = MATERIAL) -> list:
    """[(phase, duration, (c_in, T_in, T_wall))] of the design's cycle (p3b.simulate_a.cycle_schedule;
    cached: 180 designs share three scenario values)."""
    return list(_schedule(material, *(float(point[k]) for k in SCENARIO_KEYS + DESIGN_KEYS)))


def cycle_time(point: dict, material: str = MATERIAL) -> float:
    """t_A + t_D (s)."""
    return float(sum(d for _, d, _ in schedule(point, material)))


def _key(design: dict) -> tuple:
    return tuple(round(float(design[k]), 12) for k in DESIGN_KEYS)


def _finite(x):
    return float(x) if x is not None and math.isfinite(float(x)) else None


# ---- the arms' predictions of W_CSS ------------------------------------------------------------------------
def initial_state_a(point: dict, material: str = MATERIAL, n_cells: int = 128):
    """The stored state (128 x (log c, log x, log T) + (log c_out, log T_out)) of the pre-wetted bed at the
    point's feed, as the reference stores its first snapshot (p3b.store.Coarsener on the uniform state)."""
    import torch

    from p3b.simulate_a import prewet_state, setup_a
    from p3b.store import Coarsener
    pt = {k: DESIGN_BOX[k][0] for k in DESIGN_KEYS}            # the bed's start does not depend on the design
    pt.update({k: point[k] for k in SCENARIO_KEYS})
    col, sch = setup_a(pt, material, n_cells)
    c_in = sch[0][2][0]
    y = prewet_state(col, c_in, float(point["T_ads"]))
    cz = Coarsener("A", n_cells, n_cells, model=col, c_in=c_in)
    cz.add_cycle(0, np.zeros(1), np.concatenate([y, np.zeros(n_cells)])[None], np.zeros((1, 7)))
    x = np.concatenate([cz.channels[0][0].reshape(-1), cz.outlet[0][0]]).astype(float)
    return torch.tensor(x, dtype=torch.float64)


def _times(sch, n_cycles: int, n_snap: int = N_SNAP) -> np.ndarray:
    """Snapshot times (n_cycles, n_snap): 100 per half-cycle, uniform on [start, end) (p3b.simulate_a)."""
    half = n_snap // 2
    (_, ta, _), (_, td, _) = sch
    one = np.concatenate([np.arange(half) * ta / half, ta + np.arange(half) * td / half])
    return np.stack([k * (ta + td) + one for k in range(n_cycles)])


def design_dataset(points: list, material: str = MATERIAL, n_snap: int = N_SNAP):
    """A p3b.latent.data.Dataset holding what p3b.eval.rollout reads for each design: its first stored
    state (X[j, 0, 0], the pre-wetted bed; X is an expanded view, no reference exists), the raw inputs and
    features of every interval (p3b.latent.data._inputs) and the snapshot times."""
    import torch

    from p3b.latent.data import Dataset, _inputs
    n_cycles = {int(p["n_cycles"]) for p in points}
    if len(n_cycles) != 1:
        raise ValueError("the designs of one search share one cycle count")
    n_cycles = n_cycles.pop()
    x0s, raw, feat, t, metas, cache = [], [], [], [], [], {}
    for p in points:
        k = (round(p["RH_ads"], 12), round(p["T_ads"], 12), round(p["v"], 12))
        if k not in cache:
            cache[k] = initial_state_a(p, material)
        sch = schedule(p, material)
        meta = {"system": "A", "schedule": sch, "point": p}
        r, f = _inputs(meta, n_cycles, n_snap)
        x0s.append(cache[k])
        raw.append(np.array(r))
        feat.append(np.array(f))
        t.append(_times(sch, n_cycles, n_snap))
        metas.append(meta)
    X0 = torch.stack(x0s)
    tt = lambda a: torch.tensor(np.stack(a), dtype=torch.float64)  # noqa: E731
    return Dataset(X0[:, None, None, :].expand(len(points), 1, n_snap, X0.shape[-1]), tt(raw), tt(feat), tt(t),
                   metas, "A", 128)


def latent_w_css(arm, points: list, material: str = MATERIAL, h_steps: int = 1, batch: int | None = None) -> np.ndarray:
    """W_CSS of a learned arm (p3b.train.trainer.Arm with its autoencoder) at each design: the study's batched
    rollout (p3b.eval.rollout.rollouts) over n_cycles from the pre-wetted bed, W of the last cycle from the
    arm's own outlet; NaN where the rollout failed before the end."""
    import torch

    from p3b.eval import rollout as ro
    from p3b.eval.metrics import release
    ds = design_dataset(points, material)
    n_cycles = int(points[0]["n_cycles"])
    res = ro.rollouts(arm, ds, n_cycles, h_steps, track=False, batch=batch or ro.BATCH)
    out = np.full(len(points), np.nan)
    for j, r in enumerate(res):
        if r.failed_cycle is not None:
            continue
        w = release(r.X[..., -2:], ds.raw_inputs[j, :n_cycles], ds.t[j, :n_cycles], "A")[-1]
        out[j] = float(w) if bool(torch.isfinite(w)) else np.nan
    return out


def _w_from_file(path, point: dict, material: str) -> float:
    """W of the last cycle from a stored solver file's own outlet (NaN if it stopped early)."""
    import torch

    from p3b.eval.metrics import release
    from p3b.latent.data import _inputs
    if path is None or not os.path.exists(path):
        return float("nan")
    with np.load(path, allow_pickle=False) as d:
        outlet, t = d["outlet"].astype(float), d["t"].astype(float)
    n_cycles = int(point["n_cycles"])
    if outlet.shape[0] != n_cycles:
        return float("nan")
    raw, _ = _inputs({"system": "A", "schedule": schedule(point, material), "point": point}, n_cycles, t.shape[1])
    w = release(torch.tensor(outlet), torch.tensor(np.array(raw)), torch.tensor(t), "A")[-1]
    return float(w) if bool(torch.isfinite(w)) else float("nan")


def c_w_css(points: list, material: str, tmp_dir: str, n_cells: int = C_CELLS) -> np.ndarray:
    """W_CSS of arm C at each design (run_c at n_cells, stored at 128 cells; each file removed once read)."""
    from p3b.solvers.coarse import run_c
    os.makedirs(tmp_dir, exist_ok=True)
    out = np.full(len(points), np.nan)
    for j, p in enumerate(points):
        path = os.path.join(tmp_dir, f"h6_C{n_cells}_{j}.npz")
        res = run_c("A", p, material, N_c=n_cells, path=path, n_snap=N_SNAP, n_target=128)
        out[j] = _w_from_file(path if res.ok else None, p, material)
        if os.path.exists(path):
            os.remove(path)
    return out


def cplusl_w_css(mult, points: list, material: str, K: int, tmp_dir: str, n_coarse: int = C_CELLS,
                 chunk: int = 20) -> np.ndarray:
    """W_CSS of C+L at each design: its implicit-Euler rollout (rollout_cplusl_each, `chunk` designs per batch,
    a failed batch redone one design at a time), W from its own outlet; files removed once read."""
    from p3b.train.cplusl import rollout_cplusl_each
    os.makedirs(tmp_dir, exist_ok=True)
    out = np.full(len(points), np.nan)
    for a in range(0, len(points), chunk):
        idx = list(range(a, min(a + chunk, len(points))))
        paths = [os.path.join(tmp_dir, f"h6_CL_{j}.npz") for j in idx]
        got = rollout_cplusl_each(mult, [points[j] for j in idx], material, n_coarse, 128, N_SNAP, K, paths)
        for j, p in zip(idx, got):
            out[j] = _w_from_file(p, points[j], material)
        for p in paths:
            if os.path.exists(p):
                os.remove(p)
    return out


# ---- the reference -----------------------------------------------------------------------------------------
def reference_w_css(point: dict, material: str = MATERIAL, N_z: int = N_Z_REF, n_snap: int = N_SNAP) -> dict:
    """The reference column over point["n_cycles"] cycles: W per cycle from its exact cumulative ports (the
    gate's cycle_release: net water out from snapshot n_snap/2 to the next cycle's start, the final ports for
    the last cycle), W_CSS = the last cycle's W, and its CSS cycle (p3b.gates.css_cycle; None if not reached)."""
    from p3b import gates
    from p3b.simulate_a import simulate_trajectory_a
    start, des = [], []

    def on_cycle(k, t, y, ports):
        net = ports[:, 1] - ports[:, 0]
        start.append(float(net[0]))
        des.append(float(net[n_snap // 2]))
    res = simulate_trajectory_a(point, material, N_z, n_snap=n_snap, on_cycle=on_cycle)
    if not res.ok:
        return {"ok": False, "W": [], "W_css": None, "css_cycle": None, "message": res.message, "cpu_s": res.cpu_s}
    end = res.final_ports[1] - res.final_ports[0]
    W = [(start[k + 1] if k + 1 < len(start) else end) - des[k] for k in range(len(des))]
    return {"ok": True, "W": W, "W_css": W[-1], "css_cycle": gates.css_cycle(np.asarray(W)), "message": "ok",
            "cpu_s": res.cpu_s}


# ---- search, benchmark, regret ------------------------------------------------------------------------------
def search(scenario: dict, predict_w, material: str = MATERIAL, n_cycles: int = 13, designs: list | None = None) -> dict:
    """One arm's search: predict_w(points) -> W_CSS per design (NaN = failed), productivity W/(t_A + t_D),
    and the argmax (first among the largest finite values in grid order; None if none is finite)."""
    designs = designs or design_grid()
    points = [design_point(scenario, d, n_cycles) for d in designs]
    W = np.asarray(predict_w(points), dtype=float)
    if W.shape != (len(points),):
        raise ValueError(f"the predictor returned shape {W.shape} for {len(points)} designs")
    tc = np.array([cycle_time(p, material) for p in points])
    prod = W / tc
    ok = np.isfinite(prod)
    best = int(np.flatnonzero(ok)[np.argmax(prod[ok])]) if ok.any() else None
    return {"scenario": int(scenario.get("index", 0)), "point": {k: float(scenario[k]) for k in SCENARIO_KEYS},
            "n_cycles": int(n_cycles), "designs": designs, "W_css": [_finite(x) for x in W],
            "t_cycle": [float(x) for x in tc], "productivity": [_finite(x) for x in prod], "argmax": best,
            "optimum": None if best is None else {k: designs[best][k] for k in DESIGN_KEYS},
            "pred_productivity": None if best is None else float(prod[best]), "n_failed": int((~ok).sum())}


def regret(ref_prod_opt, best) -> float | None:
    """r = 1 - ref_prod(arm optimum) / best ref_prod in the benchmark set (L452-453)."""
    if ref_prod_opt is None or best is None or not best > 0:
        return None
    return 1.0 - float(ref_prod_opt) / float(best)


def benchmark_scenario(scenario: dict, optima: dict, reference, n_cycles: int, material: str = MATERIAL,
                       searches: dict | None = None, missing=()) -> dict:
    """The scenario's record: the reference at the 20 Sobol designs and at every arm-seed optimum (optima:
    {arm: {seed: design or None}}; identical designs simulated once), the benchmark set, its best, and each
    arm-seed's regret. reference(point) -> {"ok", "W_css", "css_cycle", ...}."""
    cache = {}

    def ref(design):
        k = _key(design)
        if k not in cache:
            pt = design_point(scenario, design, n_cycles)
            r = dict(reference(pt))
            tc = cycle_time(pt, material)
            w = _finite(r.get("W_css"))
            cache[k] = {"ref_W_css": w, "t_cycle": tc, "ref_productivity": None if w is None else w / tc,
                        "css_cycle": r.get("css_cycle"), "ref_ok": bool(r.get("ok", w is not None)),
                        "ref_message": r.get("message"), "ref_cpu_s": r.get("cpu_s")}
        return cache[k]
    bm = [{"source": "sobol", "sobol_index": i, "design": d, **ref(d)}
          for i, d in enumerate(sobol_designs(int(scenario.get("index", 0))))]
    opt_rec = {}
    for arm in H6_ARMS:
        for seed, d in sorted(optima.get(arm, {}).items(), key=lambda kv: int(kv[0])):
            s = str(int(seed))
            info = {"design": d}
            if searches and arm in searches and int(seed) in searches[arm]:
                sr = searches[arm][int(seed)]
                info.update(grid_index=sr.get("argmax"), pred_productivity=sr.get("pred_productivity"),
                            n_failed=sr.get("n_failed"))
            if d is None and searches and arm in searches and int(seed) in searches[arm]:
                info["no_finite_design"] = True                   # the search ran; every design failed (M7)
            if d is not None:
                r = ref(d)
                info.update(ref_productivity=r["ref_productivity"], ref_W_css=r["ref_W_css"], css_cycle=r["css_cycle"])
                bm.append({"source": "optimum", "arm": arm, "seed": int(seed), "design": d, **r})
            opt_rec.setdefault(arm, {})[s] = info
    vals = [(b["ref_productivity"], i) for i, b in enumerate(bm) if b["ref_productivity"] is not None]
    best, bi = max(vals) if vals else (None, None)
    reg = {arm: {s: (1.0 if info.get("no_finite_design") else regret(info.get("ref_productivity"), best))
                 for s, info in seeds.items()} for arm, seeds in opt_rec.items()}
    src = None if bi is None else (f"sobol {bm[bi]['sobol_index']}" if bm[bi]["source"] == "sobol"
                                   else f"{bm[bi]['arm']} seed {bm[bi]['seed']}")
    return {"index": int(scenario.get("index", 0)), "point": {k: float(scenario[k]) for k in SCENARIO_KEYS},
            "n_cycles": int(n_cycles), "regret": reg, "best": best, "best_source": src, "benchmark": bm,
            "optima": opt_rec, "reference_runs": len(cache), "missing": [list(m) for m in missing]}


def run_scenario(scenario: dict, predictors: dict, reference, n_cycles: int, material: str = MATERIAL) -> dict:
    """In one process: every arm-seed's search (predictors: {arm: {seed: predict_w}}) then the benchmark."""
    searches = {arm: {int(s): search(scenario, p, material, n_cycles) for s, p in seeds.items()}
                for arm, seeds in predictors.items()}
    optima = {arm: {s: r["optimum"] for s, r in seeds.items()} for arm, seeds in searches.items()}
    return benchmark_scenario(scenario, optima, reference, n_cycles, material, searches)


# ---- files -----------------------------------------------------------------------------------------------
_CODE = {"U": "u", "U+F": "uf", "S": "s", "C": "c", "C+L": "cl"}      # p3b.train.cells._ARM


def search_job_name(arm: str, seed: int, scenario: int) -> str:
    return f"p3b-h6-{_CODE[arm]}-s{int(seed)}-sc{int(scenario)}"


def search_file_name(arm: str, seed: int, scenario: int) -> str:
    return f"h6_search_{_CODE[arm]}_s{int(seed)}_sc{int(scenario)}.json"


def reference_job_name(scenario: int) -> str:
    return f"p3b-h6-ref-sc{int(scenario)}"


def reference_file_name(scenario: int) -> str:
    return f"h6_reference_sc{int(scenario)}.json"


def _dump(path: str, obj) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)
    return path


@functools.lru_cache(maxsize=1)
def _commit():
    from p3b.provenance import git_commit
    return git_commit()


def _meta(extra: dict | None = None) -> dict:
    git_commit = _commit
    return {"material": MATERIAL, "key": KEY, "grid_shape": list(GRID_SHAPE), "design_keys": list(DESIGN_KEYS),
            "box": {k: list(v) for k, v in DESIGN_BOX.items()}, "n_sobol": N_SOBOL, "sobol_seed": SOBOL_SEED,
            "arms": list(H6_ARMS), "seeds": dict(H6_SEEDS), "c_cells": C_CELLS, "n_snap": N_SNAP,
            "commit": git_commit(), "choices": list(CHOICES), **(extra or {})}


def write_search(out_dir: str, arm: str, seed: int, scenario: int, result: dict, meta: dict | None = None) -> str:
    """out_dir/h6_search_<arm>_s<seed>_sc<scenario>.json: the search result and its meta."""
    m = dict(meta or {}, arm=arm, seed=int(seed), scenario=int(scenario))
    m.setdefault("n_cycles", result["n_cycles"])
    return _dump(os.path.join(out_dir, search_file_name(arm, seed, scenario)), {"meta": _meta(m), "search": result})


def load_searches(root: str, scenario: int, n_cycles: int) -> tuple:
    """({arm: {seed: search}}, missing [(arm, seed)]) of one scenario, from files anywhere under root (as a
    Kaggle kernel mounts its inputs). Two different copies of one file are an error; a search run at
    another cycle count is an error."""
    import hashlib
    out, missing = {}, []
    for arm in H6_ARMS:
        for seed in range(H6_SEEDS[arm]):
            hits = glob.glob(os.path.join(root, "**", search_file_name(arm, seed, scenario)), recursive=True)
            if len({hashlib.sha256(open(h, "rb").read()).hexdigest() for h in hits}) > 1:
                raise RuntimeError(f"{search_file_name(arm, seed, scenario)} found {len(hits)} times under {root}, "
                                   "not all the same file")
            if not hits:
                missing.append((arm, seed))
                continue
            with open(hits[0]) as f:
                rec = json.load(f)
            s = rec["search"]
            if int(s["n_cycles"]) != int(n_cycles) or int(rec["meta"].get("n_cycles", n_cycles)) != int(n_cycles):
                raise ValueError(f"{hits[0]}: searched at {s['n_cycles']} cycles, the H6 run uses {n_cycles}")
            if int(s["scenario"]) != int(scenario):
                raise ValueError(f"{hits[0]}: scenario {s['scenario']}, expected {scenario}")
            out.setdefault(arm, {})[seed] = s
    return out, missing


def reference_job(scenario_index: int, search_root: str, out_dir: str, n_cycles: int, material: str = MATERIAL,
                  N_z: int = N_Z_REF, reference=None, scenarios: list | None = None) -> str:
    """The scenario's reference stage: reads its searches under search_root, re-simulates the optima and
    the Sobol designs, and writes out_dir/h6_reference_sc<i>.json (the scenario record of h6_regret.json)."""
    scen = (scenarios or load_scenarios())[int(scenario_index)]
    if int(scen.get("index", scenario_index)) != int(scenario_index):
        raise ValueError(f"scenario {scenario_index} has index {scen.get('index')}")
    searches, missing = load_searches(search_root, scenario_index, n_cycles)
    if reference is None:
        def reference(pt):
            return reference_w_css(pt, material, N_z)
    optima = {arm: {s: r["optimum"] for s, r in seeds.items()} for arm, seeds in searches.items()}
    rec = benchmark_scenario(scen, optima, reference, n_cycles, material, searches, missing)
    rec["meta"] = _meta({"n_cycles": int(n_cycles), "N_z": int(N_z)})
    return _dump(os.path.join(out_dir, reference_file_name(scenario_index)), rec)


def write_regret(path: str, records: list, meta: dict | None = None) -> str:
    """h6_regret.json:
        {"regret": {arm: {seed: [regret per scenario, scenario-index order]}},   <- p3b.stats.analysis reads this
         "scenarios": [{"index", "point", "regret": {arm: {seed: r}}, "best", "best_source", "benchmark",
                        "optima", "n_cycles", "missing", "reference_runs"}, ...],
         "meta": {...}}
    An arm-seed whose search found no finite design has regret 1 (M7); a regret that does not exist (a failed
    reference run, a missing search) is null."""
    recs = sorted(records, key=lambda r: int(r["index"]))
    idx = [int(r["index"]) for r in recs]
    if len(set(idx)) != len(idx):
        raise ValueError(f"duplicate scenario indices {idx}")
    reg = {arm: {str(s): [r["regret"].get(arm, {}).get(str(s)) for r in recs] for s in range(H6_SEEDS[arm])}
           for arm in H6_ARMS}
    scen = [{k: v for k, v in r.items() if k != "meta"} for r in recs]
    m = _meta(meta)
    m.update(scenario_indices=idx, n_cycles=sorted({int(r.get("n_cycles", 0)) for r in recs}))
    return _dump(path, {"regret": reg, "scenarios": scen, "meta": m})


def collect(root: str, out_path: str, expect: int = 8) -> str:
    """Every h6_reference_sc<i>.json under root (one per scenario) -> h6_regret.json; fewer than `expect`
    scenarios is an error (H6 is computed on all eight or not at all)."""
    recs = {}
    for p in sorted(glob.glob(os.path.join(root, "**", "h6_reference_sc*.json"), recursive=True)):
        with open(p) as f:
            r = json.load(f)
        if int(r["index"]) in recs and recs[int(r["index"])] != r:
            raise RuntimeError(f"two different records of scenario {r['index']} under {root}")
        recs[int(r["index"])] = r
    if len(recs) != expect:
        raise FileNotFoundError(f"{len(recs)} scenario records under {root}, expected {expect}")
    metas = [r.get("meta", {}) for r in recs.values()]
    return write_regret(out_path, list(recs.values()),
                        {"N_z": sorted({m.get("N_z") for m in metas if m.get("N_z") is not None}),
                         "record_commits": sorted({m.get("commit") for m in metas if m.get("commit")})})


# ---- the cells and the Kaggle search stage --------------------------------------------------------------------
def h6_cells(cs) -> list:
    """The five H6 arms' A-primary full-data cells among cs (C: its one deterministic cell), in arm order."""
    return [c for arm in H6_ARMS for c in cs
            if c.arm == arm and (c.system, c.material, c.size) == ("A", MATERIAL, "full") and "|" not in c.arm]


def search_cell(arm: str, seed: int, pilot: dict):
    """(cell, ladder config) of an arm-seed's H6 search: the arm's trained full-data cell (never retrained: the H3a
    ladder is rollout-only, R7), rolled out under the key's fixes (pilot["ladder"]) if it is projected (S: the
    ladder's h and integrator); other arms keep the base h and RK4 (R6 item 22; p3b.ladder.config)."""
    from p3b.ladder import config
    from p3b.train.cells import Cell
    lad = config(arm, tuple(pilot.get("ladder") or ()), pilot.get("h_steps"), pilot.get("kappa"))
    return Cell(arm, "A", MATERIAL, "full", int(seed)), lad


def search_job(arm: str, seed: int, scenario_index: int, out_dir: str, pilot: dict, n_cycles: int,
               data_dir: str | None = None, weights_from: str | None = None, quick: dict | None = None,
               scenarios: list | None = None) -> str:
    """One arm-seed's search in a Kaggle kernel: the trained cell (weights found under weights_from with the
    SHA-256 its training recorded; the autoencoder from its own job), as p3b.train.cells.evaluate_cell builds
    it (the standardiser and time scale from the training pool in data_dir), then `search` on the scenario."""
    import torch

    from p3b.train.cells import Cell, _build, _find_weights, _pool_size, _sha, _train_files, job_name
    q = quick or {}
    scen = (scenarios or load_scenarios())[int(scenario_index)]
    cell, lad = search_cell(arm, seed, pilot)
    h_search = lad["h_steps"]
    tmp = os.path.join(out_dir, f"h6_tmp_{_CODE[arm]}_s{seed}_sc{scenario_index}")
    meta = {"cell": job_name(cell), "n_cycles": int(n_cycles), "pilot": pilot}
    if arm in LATENT:
        from p3b.latent.data import load_set
        wpath = _find_weights(cell, weights_from or out_dir)
        files, _ = _train_files(data_dir, "full", _pool_size(cell, q))
        ds = load_set(files)
        model, _, _, bmeta = _build(cell, pilot, q, ds, out_dir)
        del ds
        model.dyn.load_state_dict(torch.load(wpath))
        model.integrator = lad["integrator"]         # the ladder at rollout (R7): the same weights
        meta.update(weights={"file": os.path.basename(wpath), "sha256": _sha(wpath)}, autoencoder=bmeta["autoencoder"],
                    h_steps=h_search, ladder=lad)

        def predict(points):
            return latent_w_css(model, points, MATERIAL, h_search, q.get("batch"))
    elif arm == "C":
        def predict(points):
            return c_w_css(points, MATERIAL, tmp, C_CELLS)
    elif arm == "C+L":
        from p3b.solvers.c_plus_l import Multipliers
        wpath = _find_weights(cell, weights_from or out_dir)
        torch.manual_seed(cell.seed)
        mult = Multipliers(n_out=3)
        mult.load_state_dict(torch.load(wpath))
        meta.update(weights={"file": os.path.basename(wpath), "sha256": _sha(wpath)}, K=pilot["K"])

        def predict(points):
            return cplusl_w_css(mult, points, MATERIAL, pilot["K"], tmp, C_CELLS)
    else:
        raise ValueError(f"{arm!r} is not an H6 arm {H6_ARMS}")
    import time
    t0 = time.process_time()
    res = search(scen, predict, MATERIAL, n_cycles)
    meta["cpu_s"] = time.process_time() - t0
    if os.path.isdir(tmp) and not os.listdir(tmp):
        os.rmdir(tmp)
    return write_search(out_dir, arm, seed, scenario_index, res, meta)
