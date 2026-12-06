"""The training budget from measured per-iteration costs (docs/compute_3B.md, Sections 2 and 3).

Training runs per arm come from the PREREG design table and the descriptive sensitivities; the cost of
one run is seconds per iteration (one thread, `results/timing_arms.json`, Kaggle) times the iteration
count, both chosen in the pilot (PREREG 10: one iteration count for every arm, h RK4 steps per
snapshot interval). h = 4 was not timed by the timing kernels: it is extrapolated linearly through h = 1 and 2
(cost = a + b h), except the structured arms' training (S, S-L, S-M, S-Pi; U-long trains for S's wall-clock): the
r8 diagnostic (results/r8_diag/out/train_diag.json, Kaggle, one thread) measured S's 2,000-iteration training at
h = 2 and h = 4, and where that ratio is materially (> 10 %) above the linear model's, the structured arms' h = 4
cost per iteration is their measured h = 2 cost times S's measured ratio. Assumptions: the ratio is measured for S
only and carried over to S-L, S-M and S-Pi; it is a ratio of whole-kernel minutes (training plus 20 checkpoint saves,
a 16-trajectory one-cycle validation rollout and an h check, all at the run's h); the h = 2 run skipped 329 of 2,000
iterations (a skipped iteration stops before the backward pass), so the ratio is, if anything, an upper bound. The
evaluation's rollout steps keep the linear model.
h is priced PER KEY (AgentHub ruling 2026-12-04, R8 item 4; PREREG 10 chooses h per key): jobs(), need() and
ladder_reevaluation() take h as an int (every key) or a dict {key: steps}; each cell is priced at its key's h, the
floor and H6 (A-primary only) at A-primary's. The reduction order is PREREG Section 11 / compute_3B Section 3.

`need` (T8 DOC-2, DOC-7, R1-6) is the whole confirmatory need, every block from a measured cost: latent
training, C+L training at the pilot's K (results/timing_cplusl_train.json; only measured K are accepted),
every autoencoder (study, gate wave, sensitivities, under the R1 loss or plain MSE), the evaluation of
every cell on every set, arm C and MUSCL-C, the H6 searches with their reference checks, and the
confirmatory reference data; in one-run CPU hours and in Kaggle session hours, the ceiling's unit (PREREG
Section 11; scripts/ceiling_ledger.py counts it). The unmeasured costs come from one timing kernel
(scripts/time_ceiling.py, results/timing_ceiling.json).

    python scripts/budget.py [--iterations 8000] [--n-css 13]
"""
from __future__ import annotations

import argparse
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# seeds per design cell (PREREG design table); learning curve = 3 sizes (16, 64, 128) x 3 seeds
DESIGN = {
    "U":      {"A_full": 5, "A_32": 5, "A_lc": 9, "Arep": 6, "B": 10},
    "U+F":    {"A_full": 5, "A_32": 5, "Arep": 6, "B": 10},
    "U-long": {"A_full": 3},
    "P":      {"A_full": 5, "A_32": 5, "A_lc": 9, "Arep": 6},
    "S":      {"A_full": 5, "A_32": 5, "A_lc": 9, "Arep": 6, "B": 10},
    "S-L":    {"A_full": 5, "A_32": 5, "B": 6},
    "S-M":    {"A_full": 5},
    "S-Pi":   {"A_full": 5},
    "FNO":    {"A_full": 3, "A_32": 3},
    "C+L":    {"A_full": 3, "A_32": 3},
}
# descriptive sensitivities (PREREG 6): U, U+F, S, 3 seeds each; the autoencoder loss (R1): U and S, 3 seeds
SENSITIVITIES = {"degraded": {"U": 3, "U+F": 3, "S": 3}, "latent_dim": {"U": 3, "U+F": 3, "S": 3},
                 "ae_loss": {"U": 3, "S": 3}}


def training_runs() -> dict:
    runs = {a: sum(c.values()) for a, c in DESIGN.items()}
    for sens in SENSITIVITIES.values():
        for a, n in sens.items():
            runs[a] += n
    return runs


STRUCTURED = ("S", "S-L", "S-M", "S-Pi")            # their h = 4 training takes S's measured h4/h2 ratio
H4_MATERIAL = 0.10                                   # the measured ratio is used when > 10 % above the linear model's


def _linear_s_per_iteration(t: dict, arm: str, h: int) -> float:
    s1, s2 = t[f"{arm}|h1|t1"]["wall_s_per_iteration"], t[f"{arm}|h2|t1"]["wall_s_per_iteration"]
    return s1 + (s2 - s1) * (h - 1)                      # a + b h through (1, s1) and (2, s2)


def _s_per_iteration(timing: dict, arm: str, h: int) -> float:
    m = timing.get("h4_over_h2")
    if h == 4 and m and arm in STRUCTURED:
        return timing["train"][f"{arm}|h2|t1"]["wall_s_per_iteration"] * m["ratio"]
    return _linear_s_per_iteration(timing["train"], arm, h)


def measured_h4_ratio(results: str) -> dict | None:
    """S's measured 2,000-iteration minutes at h = 4 over h = 2 (the r8 diagnostic, Kaggle, one thread)."""
    p = os.path.join(results, "r8_diag", "out", "train_diag.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    if not all(k in d and "minutes" in d[k] for k in ("S@h2", "S@h4")):
        return None
    mins = {k: d[k]["minutes"] for k in ("S@h2", "S@h4")}
    return {"minutes": mins, "ratio": mins["S@h4"] / mins["S@h2"],
            "skipped": {k: d[k].get("skipped_total") for k in ("S@h2", "S@h4")},
            "source": "results/r8_diag/out/train_diag.json"}


def h4_multiplier(train: dict, measured: dict | None) -> float | None:
    """The measured ratio, if materially above the linear model's h4/h2 for S (train: the timing table)."""
    if not measured:
        return None
    model = _linear_s_per_iteration(train, "S", 4) / _linear_s_per_iteration(train, "S", 2)
    return measured["ratio"] if measured["ratio"] > model * (1 + H4_MATERIAL) else None


def _check_h(h) -> None:
    if not isinstance(h, int):
        missing = [k for k in (P_KEY, R_KEY, B_KEY) if k not in h]
        if missing:
            raise KeyError(f"h has no steps for {missing}")


def _hk(h, key: str) -> int:
    """A key's h: h itself if an int, else h[key] (KeyError if the dict lacks the key)."""
    return h if isinstance(h, int) else int(h[key])


def run_hours(timing: dict, arm: str, iterations: int, h: int, c_plus_l_hours: float | None = None) -> float:
    if arm == "C+L":
        if c_plus_l_hours is None:
            raise ValueError("C+L was not timed: pass c_plus_l_hours")
        return c_plus_l_hours
    return _s_per_iteration(timing, "S" if arm == "U-long" else arm, h) * iterations / 3600


def training_budget(timing: dict, iterations: int, h: int, c_plus_l_hours: float = 1.0) -> dict:
    runs = training_runs()
    hours = {a: run_hours(timing, a, iterations, h, c_plus_l_hours) for a in runs}
    per_arm = {a: runs[a] * hours[a] for a in runs}
    lc = DESIGN["U"]["A_lc"] // 9                         # one seed at each of sizes 16 and 128
    reductions = [
        ("degraded-data sensitivity", sum(n * hours[a] for a, n in SENSITIVITIES["degraded"].items())),
        ("U-long", per_arm["U-long"]),
        ("S-Pi", per_arm["S-Pi"]),
        ("latent-dimension sensitivity", sum(n * hours[a] for a, n in SENSITIVITIES["latent_dim"].items())),
        ("autoencoder-loss sensitivity", sum(n * hours[a] for a, n in SENSITIVITIES["ae_loss"].items())),
        ("MUSCL-C", 0.0),                                 # no training; its evaluation is in the C block
        ("learning-curve sizes 16 and 128 to 2 seeds", sum(2 * lc * hours[a] for a in ("U", "P", "S"))),
        ("System B S-L", DESIGN["S-L"]["B"] * hours["S-L"]),
    ]
    return {"iterations": iterations, "h": h, "runs": runs, "hours_per_run": hours, "per_arm": per_arm,
            "total": sum(per_arm.values()), "unmeasured": ["C+L"],
            "reductions": [{"step": s, "hours": v} for s, v in reductions]}


def evaluation_hours(s_per_interval: float, rollouts: int = 120, cycles: int = 60, snaps: int = 200) -> float:
    """compute_3B Section 2's evaluation line: about 120 projected-arm rollouts of a test set, 60 cycles of
    200 snapshot intervals, at a measured cost per interval for the whole batch."""
    return rollouts * cycles * snaps * s_per_interval / 3600


def evaluation_hours_from(timing2: dict, h: int, batched: bool = True, batch: int = 48) -> float:
    """From S's measured rollout step (time_arms --batch): one 48-trajectory batch, or 48 single rollouts."""
    st = timing2["step_S"]
    if batched:
        return evaluation_hours(st[f"h{h}|b{batch}"]["wall_s_per_interval"])
    return batch * evaluation_hours(st[f"h{h}|b1"]["wall_s_per_interval"])


def session_throughput(timing2: dict, arm: str, n: int, h: int = 2) -> float:
    """Runs per unit time of n one-thread jobs in one session, relative to one job alone."""
    c = timing2["concurrent"]
    alone = c[f"{arm}|h{h}|n1"]["wall_s_per_iteration"][0]
    walls = c[f"{arm}|h{h}|n{n}"]["wall_s_per_iteration"]
    return sum(alone / w for w in walls)



# ---- the whole need (T8 DOC-2, DOC-7, R1-6) --------------------------------------------------------------
# Cell-level design, mirroring p3b.train.cells.DESIGN (tests/test_budget_cells.py checks the counts there).
P_KEY, R_KEY, B_KEY = "A_MOF-303", "A_Al-fumarate", "B"
_LC = [(P_KEY, 16, 3), (P_KEY, 64, 3), (P_KEY, 128, 3)]
CELL_DESIGN = {
    "U":       [(P_KEY, "full", 5), (P_KEY, 32, 5), *_LC, (R_KEY, "full", 3), (R_KEY, 32, 3), (B_KEY, "full", 5), (B_KEY, 32, 5)],
    "U+F":     [(P_KEY, "full", 5), (P_KEY, 32, 5), (R_KEY, "full", 3), (R_KEY, 32, 3), (B_KEY, "full", 5), (B_KEY, 32, 5)],
    "U-long":  [(P_KEY, "full", 3)],
    "P":       [(P_KEY, "full", 5), (P_KEY, 32, 5), *_LC, (R_KEY, "full", 3), (R_KEY, 32, 3)],
    "S":       [(P_KEY, "full", 5), (P_KEY, 32, 5), *_LC, (R_KEY, "full", 3), (R_KEY, 32, 3), (B_KEY, "full", 5), (B_KEY, 32, 5)],
    "S-L":     [(P_KEY, "full", 5), (P_KEY, 32, 5), (B_KEY, "full", 3), (B_KEY, 32, 3)],
    "S-M":     [(P_KEY, "full", 5)],
    "S-Pi":    [(P_KEY, "full", 5)],
    "FNO":     [(P_KEY, "full", 3), (P_KEY, 32, 3)],
    "C+L":     [(P_KEY, "full", 3), (P_KEY, 32, 3)],
    "C":       [(P_KEY, "full", 1), (R_KEY, "full", 1), (B_KEY, "full", 1)],
    "MUSCL-C": [(P_KEY, "full", 1)],
}
# the descriptive sensitivities as cells (cells.sensitivity_cells): kind -> arms, (key, size), 3 seeds
SENS_CELLS = {"noise": (("U", "U+F", "S"), (P_KEY, 32)), "d+": (("U", "U+F", "S"), (P_KEY, "full")),
              "aemse": (("U", "S"), (P_KEY, "full"))}
LATENT = ("U", "U+F", "U-long", "P", "S", "S-L", "S-M", "S-Pi", "FNO")
WITH_AE = ("U", "U+F", "U-long", "P", "S", "S-L", "S-M", "S-Pi")           # cells.LEARNED_WITH_AE
D_GRID_N = 5                                                               # cells.D_GRID (16, 24, 32, 48, 64)
POOL = 256                                                                 # design.SET_SIZES train pool
AE_EPOCHS = 60                                                             # PREREG Section 4
N_SNAP = 200
BATCH = 48                                                                 # p3b.eval.rollout.BATCH
# (trajectories, cycles) per set (p3b.design.SET_SIZES); every cell is scored on the validation sets after
# training and on the test sets that exist for its system (OOD: A-primary only)
SETS = {key: {"validation": (32, 6), "long_validation": (4, 60), "long_test": (48, 60)} for key in (P_KEY, R_KEY, B_KEY)}
SETS[P_KEY]["ood"] = (24, 30)
TRAIN_POOL = (256, 6)
H6 = {"scenarios": 8, "designs": 6 * 6 * 5, "sobol": 20,                   # PREREG H6
      "latent_arms": ("U", "U+F", "S"), "seeds": {"U": 5, "U+F": 5, "S": 5, "C": 1, "C+L": 3}}
OOD = (24, 30)                                                             # A-primary's OOD set (PREREG 2)
COST_WORKERS = 4                                                           # p3b.eval.cost.THREADS
SESSION_WORK_H = 11.0                                                      # a job checkpoints after 11 h (--hours)
STARTUP_S = 300.0      # per session: clone/kit, install, load; first log lines of downloaded kernels at 141-317 s


def _sens_runs() -> dict:
    out = {}
    for arms, _ in SENS_CELLS.values():
        for a in arms:
            out[a] = out.get(a, 0) + 3
    return out


def n_cells() -> int:
    return sum(n for cols in CELL_DESIGN.values() for _, _, n in cols) + sum(3 * len(a) for a, _ in SENS_CELLS.values())


def _pool(size) -> int:
    return POOL if size == "full" else int(size)


def ae_hours(t: dict, specs: list, epochs: int = AE_EPOCHS) -> float:
    """60 epochs at the measured full-data epoch time of the system and loss, scaled by the pool size."""
    return sum(epochs * t["ae"][f"{s['system']}|w{s['weight']}"]["epoch_s"] * _pool(s["size"]) / POOL
               for s in specs) / 3600


def cplusl_run_hours(t: dict, iterations: int, K: int) -> float:
    return t["cl_train"][f"K{K}"]["wall_s_per_iter"] * iterations / 3600     # KeyError if K was not timed


def _cl_eval_s_per_traj_cycle(t: dict, K: int) -> float:
    """C+L's rollout, CPU-s per trajectory-cycle, linear in K through the two measured K."""
    e = t["cl_eval"]
    ks = sorted(int(k[1:]) for k in e if k.startswith("K"))
    (k1, k2) = ks[0], ks[-1]
    per = lambda k: e[f"K{k}"]["wall_s"] / (e["n_traj"] * e["cycles"])  # noqa: E731
    return per(k1) + (per(k2) - per(k1)) * (K - k1) / (k2 - k1)


def _step_s(t: dict, h: int, arm: str = "S") -> float:
    """An arm's measured batched rollout step (48 trajectories), linear in h through h = 1 and 2; S's step
    where the arm's own was not measured (an upper bound for the unstructured arms)."""
    own = t.get("step", {}).get("U" if arm == "U-long" else arm)
    ok = own and "error" not in own and all(own[f"h{k}|b{BATCH}"].get("intervals", 1) > 0 for k in (1, 2))
    src = own if ok else t["step_S"]
    s1, s2 = (src[f"h{k}|b{BATCH}"]["wall_s_per_interval"] for k in (1, 2))
    return s1 + (s2 - s1) * (h - 1)


def latent_eval_hours(t: dict, key: str, h: int, n_arms: int, arm: str = "S") -> float:
    """Batched rollouts (48 trajectories per tensor) of every evaluated set at the arm's batched step."""
    s = _step_s(t, h, arm)
    return n_arms * sum(math.ceil(n / BATCH) * cyc * N_SNAP * s for n, cyc in SETS[key].values()) / 3600


def _traj_cycles(key: str) -> int:
    return sum(n * cyc for n, cyc in SETS[key].values())


def solver_eval_hours(t: dict, arm: str, key: str) -> float:
    """C (16 to 128 cells) or MUSCL-C (32, 64): every set's trajectory-cycles at the slowest measured cycle."""
    grids = (16, 32, 64, 128) if arm == "C" else (32, 64)
    return _traj_cycles(key) * sum(max(t[arm][f"{key}|{g}"]["cycle_cpu_s"]) for g in grids) / 3600


def job_sessions(hours: float) -> int:
    return max(1, math.ceil(hours / SESSION_WORK_H))


def session_hours(job_hours: list, startup_s: float = STARTUP_S) -> float:
    """Kaggle session time of jobs run one per session: the work plus a start-up per session."""
    return sum(h + job_sessions(h) * startup_s / 3600 for h in job_hours)


def _ref_s(t: dict, key: str) -> float:
    return max(t["reference"][key]["cycle_cpu_s"])


# ---- the job list (T8 ceiling review, 2026-11-17) ---------------------------------------------------------
REDUCTION_ORDER = ["degraded-data sensitivity", "U-long", "S-Pi", "latent-dimension sensitivity",
                   "autoencoder-loss sensitivity", "MUSCL-C", "sizes 16 and 128 to 2 seeds", "System B S-L"]
CEILING = 1300.0          # Kaggle session hours (PREREG 11, R2; p3b.train.cells.CEILING_H)
FREEZE_MARGIN = 0.10      # PREREG 11: at the freeze the core must fit under the ceiling with a margin of 10 % of it
SCENARIOS = [("all keys at 2", 2), ("all keys at 4", 4),
             ("A_MOF-303 at 4, others at 2", {P_KEY: 4, R_KEY: 2, B_KEY: 2}),
             ("A_MOF-303 and A_Al-fumarate at 4, B at 2", {P_KEY: 4, R_KEY: 4, B_KEY: 2})]
_SENS_STEP = {"degraded-data sensitivity": "noise", "latent-dimension sensitivity": "d+",
              "autoencoder-loss sensitivity": "aemse"}
GATED = ("long_test", "ood")                     # the test sets; a cell is evaluated on those its system has
VALIDATION = ("validation", "long_validation")   # scored in the cell's training job


def design_cells() -> list:
    """Every cell of p3b.train.cells.cells() and sensitivity_cells(), with how many projected arms it is also
    evaluated as (evaluate_also: U+proj for U at A-primary full and 32, U+F+proj for every U+F)."""
    out = []
    for arm, cols in CELL_DESIGN.items():
        for key, size, n in cols:
            also = 1 if (arm == "U" and key == P_KEY and size in ("full", 32)) or arm == "U+F" else 0
            out += [{"arm": arm, "key": key, "size": size, "seed": s, "sens": None, "also": also} for s in range(n)]
    for kind, (arms, (key, size)) in SENS_CELLS.items():
        out += [{"arm": a, "key": key, "size": size, "seed": s, "sens": kind, "also": 0} for a in arms for s in range(3)]
    return out


def reduce_cells(cs: list, steps) -> list:
    """The cells left after the reduction steps (p3b.train.cells.apply_reductions)."""
    def gone(c, step):
        if step in _SENS_STEP:
            return c["sens"] == _SENS_STEP[step]
        if step in ("U-long", "S-Pi", "MUSCL-C"):
            return c["arm"] == step and c["sens"] is None
        if step == "sizes 16 and 128 to 2 seeds":
            return c["size"] in (16, 128) and c["seed"] >= 2
        if step == "System B S-L":
            return c["arm"] == "S-L" and c["key"] == B_KEY
        raise KeyError(step)
    return [c for c in cs if not any(gone(c, s) for s in steps)]


def projected_evaluations(cs: list) -> int:
    return sum(c["also"] for c in cs)


def _ae_from_cells(cs: list) -> list:
    sy = lambda key: key.split("_")[0]  # noqa: E731
    study, gate_seeds, sens = [], {}, []
    for c in cs:
        if c["arm"] not in WITH_AE:
            continue
        if c["sens"]:
            s = {"kind": "sensitivity", "system": sy(c["key"]), "key": c["key"], "size": c["size"], "seed": c["seed"],
                 "weight": 0 if c["sens"] == "aemse" else 1, "sens": c["sens"]}
            if not any(x["sens"] == s["sens"] and x["seed"] == s["seed"] for x in sens):
                sens.append(s)
            continue
        s = {"kind": "study", "system": sy(c["key"]), "key": c["key"], "size": c["size"], "seed": c["seed"], "weight": 1}
        if not any((x["key"], x["size"], x["seed"]) == (s["key"], s["size"], s["seed"]) for x in study):
            study.append(s)
        if c["size"] == "full":
            gate_seeds.setdefault(c["key"], set()).add(c["seed"])
    gate = [{"kind": "gate", "system": sy(k), "key": k, "size": "full", "seed": s, "weight": 1, "d_index": j}
            for k, ss in gate_seeds.items() for s in sorted(ss) for j in range(D_GRID_N)]
    return study + gate + sens


def ae_specs() -> list:
    """Every autoencoder job: one per (system, material, size, seed) of the learned cells, the full-data MLP
    gate wave (5 d per full-data seed), and one per sensitivity kind and seed (degraded data and the next d
    with the R1 loss, R1's own with plain MSE)."""
    return _ae_from_cells(design_cells())


def _set_hours(t: dict, key: str, set_name: str, h: int, arm: str) -> float:
    n, cyc = SETS[key][set_name]
    return math.ceil(n / BATCH) * cyc * N_SNAP * _step_s(t, h, arm) / 3600


def _solver_set_hours(t: dict, arm: str, key: str, set_name: str, K: int) -> float:
    n, cyc = SETS[key][set_name]
    if arm == "C+L":
        return n * cyc * _cl_eval_s_per_traj_cycle(t, K) / 3600
    grids = (16, 32, 64, 128) if arm == "C" else (32, 64)
    return n * cyc * sum(max(t[arm][f"{key}|{g}"]["cycle_cpu_s"]) for g in grids) / 3600


def _t4(t: dict, arm: str, h: int) -> float:
    r = t.get("t4_ratio", {})
    return r.get(f"{'S' if arm == 'U-long' else arm}|h{min(h, 2)}", 1.0)


def jobs(t: dict, cs: list, iterations: int, h, K: int, n_css: int = 13, four_threads: bool = False) -> list:
    """The confirmatory jobs, each {"kind", "stage", "hours", "blocks": {block: hours}} at one thread (or, with
    four_threads, the latent training at the measured four-thread cost): reference data (stage 0), the
    autoencoders (1), the training jobs with their validation sets (2), and the evaluation of each existing
    test set per cell, the decoder-only floor, H5's decoder check on OOD, the cost jobs (alone) and H6 (3).
    h: an int (every key) or {key: steps}; each cell at its key's h, the floor and H6 at A-primary's."""
    _check_h(h)
    js = []
    hp = _hk(h, P_KEY)

    def add(kind, stage, blocks, **extra):
        js.append({"kind": kind, "stage": stage, "hours": sum(blocks.values()), "blocks": blocks, **extra})
    for key in (P_KEY, R_KEY, B_KEY):                 # reference data: chunks of at most 11 hours
        sets = {"train": TRAIN_POOL, **SETS[key]}
        for name, (n, cyc) in sets.items():
            hrs = n * cyc * _ref_s(t, key) / 3600
            k = job_sessions(hrs)
            for _ in range(k):
                add("data", 0, {"reference data (confirmatory sets)": hrs / k})
    for s in _ae_from_cells(cs):
        add("autoencoder", 1, {"autoencoders": ae_hours(t, [s])})
    for c in cs:
        arm, key = c["arm"], c["key"]
        hc = _hk(h, key)
        val = VALIDATION
        if arm in LATENT:
            tr = _s_per_iteration(t, "S" if arm == "U-long" else arm, hc) * iterations / 3600
            tr *= _t4(t, arm, hc) if four_threads else 1.0
            ev = sum(_set_hours(t, key, s, hc, arm) + c["also"] * _set_hours(t, key, s, hc, "S") for s in val)
            add("training", 2, {"training, latent arms": tr, "evaluation, latent arms": ev}, key=key)
            for s in GATED:
                if s in SETS[key]:
                    add("evaluation", 3, {"evaluation, latent arms": _set_hours(t, key, s, hc, arm)
                                          + c["also"] * _set_hours(t, key, s, hc, "S")}, key=key)
        else:                                          # C, MUSCL-C, C+L
            blocks = {"evaluation, solver arms": sum(_solver_set_hours(t, arm, key, s, K) for s in val)}
            if arm == "C+L":
                blocks["training, C+L"] = cplusl_run_hours(t, iterations, K)
            add("training", 2, blocks, key=key)
            for s in GATED:
                if s in SETS[key]:
                    add("evaluation", 3, {"evaluation, solver arms": _solver_set_hours(t, arm, key, s, K)}, key=key)
    # the decoder-only floor (R1; registered, never removed): until its own cost is measured, one projected
    # batched rollout of the long test and OOD sets per A-primary study autoencoder, at S's step
    for s in _ae_from_cells(cs):
        if s["kind"] == "study" and s["key"] == P_KEY:
            add("floor", 3, {"decoder-only floor": sum(_set_hours(t, P_KEY, x, hp, "S") for x in GATED)})
    # H5's decoder check on the OOD set (R6 item 8; kaggle/train_jobs.py --decoder-ood): one per full-data A-primary
    # study autoencoder; one forward pass of the OOD set, priced at one training epoch's cost per trajectory-cycle
    # (an upper bound: no backward pass)
    n_ood, c_ood = OOD
    for s in _ae_from_cells(cs):
        if s["kind"] == "study" and s["key"] == P_KEY and s["size"] == "full":
            ep = t["ae"][f"{s['system']}|w{s['weight']}"]["epoch_s"]
            add("decoder-ood", 3, {"decoder check on OOD": ep * n_ood * c_ood / (TRAIN_POOL[0] * TRAIN_POOL[1]) / 3600})
    # the cost of every arm (PREREG 5; R6 items 11, 20; kaggle/train_jobs.py --cost): one job per system, material
    # and arm on the full-data seed-0 cell, alone in an idle 4-thread session (never packed). A learned arm: one
    # batched rollout of the long test per evaluated arm (throughput) and one batch-1 rollout of a trajectory
    # (latency), each at the measured batched step (an upper bound for batch 1; four threads are taken as no faster
    # than one, results/timing_arms.json). A solver arm: every grid's long test on 4 worker processes (wall = CPU / 4)
    # and one trajectory per grid (latency).
    for c in cs:
        if c["size"] != "full" or c["seed"] != 0 or c["sens"] is not None or "long_test" not in SETS[c["key"]]:
            continue
        arm, key = c["arm"], c["key"]
        if arm in LATENT:
            hc = _hk(h, key)
            hrs = 2 * (_set_hours(t, key, "long_test", hc, arm) + c["also"] * _set_hours(t, key, "long_test", hc, "S"))
        else:
            cpu = _solver_set_hours(t, arm, key, "long_test", K)
            hrs = cpu / COST_WORKERS + cpu / SETS[key]["long_test"][0]
        if hrs > SESSION_WORK_H:                    # cells.cost_cell cannot resume across sessions (review minor 10)
            raise ValueError(f"the cost job of {arm} ({key}) needs {hrs:.1f} h: it does not fit one Kaggle session "
                             f"({SESSION_WORK_H:g} h of work)")
        add("cost", 3, {"cost measurement": hrs}, alone=True, key=key, arm=arm)
    # H6: per scenario, each latent model's search (180 designs batched), C's and each C+L seed's, and the
    # reference checks of the 20 Sobol points and the arms' optima, to the cyclic steady state
    de = H6["designs"]
    for _ in range(H6["scenarios"]):
        for a in H6["latent_arms"]:
            for _s in range(H6["seeds"][a]):
                add("H6", 3, {"H6 searches and reference checks":
                              math.ceil(de / BATCH) * n_css * N_SNAP * _step_s(t, hp, a) / 3600})
        add("H6", 3, {"H6 searches and reference checks": de * n_css * max(t["C"][f"{P_KEY}|32"]["cycle_cpu_s"]) / 3600})
        for _s in range(H6["seeds"]["C+L"]):
            add("H6", 3, {"H6 searches and reference checks": de * n_css * _cl_eval_s_per_traj_cycle(t, K) / 3600})
        add("H6", 3, {"H6 searches and reference checks":
                      (H6["sobol"] + sum(H6["seeds"].values())) * n_css * _ref_s(t, P_KEY) / 3600})
    return js


LADDER_PROJECTED = ("S", "S-M", "S-Pi", "S-L")             # projected arms with cells (p3b.ladder.PROJECTED_ARMS)
DG_FACTOR = 5.0          # the discrete-gradient step per RK4 step: formulation 5.4, "roughly 3 to 5 times", upper end


def ladder_reevaluation(t: dict, cs: list, h, startup_s: float = STARTUP_S) -> dict:
    """The H3a ladder's cost (R7, author's decision 4: both fixes are rollout-only, no retraining; a contingency line,
    not in the base total), if every key needed every fix: level n re-evaluates the validation and long-validation
    sets of every full-data design cell's projected arms (S, S-M, S-Pi, S-L, and U+proj, U+F+proj on U's and U+F's
    weights; H3a is judged on full-data cells) under the first n fixes; the test sets of every projected arm
    (sensitivity S cells included) are then evaluated under both fixes, at the extra cost over the base rollout.
    "halve h" doubles the RK4 steps (the rollout cost at 2 h, linear in h through the measured h = 1 and 2); the
    discrete-gradient step costs DG_FACTOR RK4 steps. One-run CPU hours per part, and Kaggle session hours of the
    jobs packed four per session (one job per cell and set). h: an int or {key: steps}, each cell at its key's h."""
    _check_h(h)
    levels, js = {1: 0.0, 2: 0.0}, []
    for n_fix, f in ((1, 1.0), (2, DG_FACTOR)):
        for c in cs:
            if c["sens"] is not None or c["size"] != "full":
                continue
            arms = ([c["arm"]] if c["arm"] in LADDER_PROJECTED else []) + ["S"] * c["also"]
            for s in VALIDATION:
                hrs = f * sum(_set_hours(t, c["key"], s, 2 * _hk(h, c["key"]), a) for a in arms)
                if hrs:
                    levels[n_fix] += hrs
                    js.append({"stage": 3 + n_fix, "hours": hrs})
    test = 0.0
    for c in cs:
        arms = ([c["arm"]] if c["arm"] in LADDER_PROJECTED else []) + ["S"] * c["also"]
        for s in GATED:
            if s in SETS[c["key"]] and arms:
                hc = _hk(h, c["key"])
                hrs = sum(DG_FACTOR * _set_hours(t, c["key"], s, 2 * hc, a) - _set_hours(t, c["key"], s, hc, a)
                          for a in arms)
                test += hrs
                js.append({"stage": 6, "hours": hrs})
    packed = packed_sessions(js, t.get("pack_slowdown", 1.0), startup_s)
    return {"levels": levels, "test_sets": test, "session_hours": packed["session_hours"],
            "sessions": packed["sessions"], "kernels": packed["kernels"],
            "assumptions": f"every key needs both fixes; 2 x the RK4 steps from level 1; the discrete-gradient step "
                           f"{DG_FACTOR:g} x an RK4 step at level 2 (formulation 5.4: 3 to 5 x); no retraining"}


def packed_sessions(js: list, slowdown: float, startup_s: float = STARTUP_S, size: int = 4) -> dict:
    """Session time with the jobs packed `size` to a kernel per stage, in order (kaggle/run_queue.py
    pack_jobs): a kernel lasts as long as its slowest member, each member slowed by `slowdown` when four
    run at once; past 11 hours of work it continues in a further session; each session pays a start-up. Jobs marked
    "alone" (the cost jobs) take sessions of their own, without the slowdown."""
    kernels = sessions = 0
    hours = 0.0
    for j in js:
        if j.get("alone"):
            n = job_sessions(j["hours"])
            kernels += 1
            sessions += n
            hours += j["hours"] + n * startup_s / 3600
    for stage in sorted({j["stage"] for j in js}):
        g = [j["hours"] for j in js if j["stage"] == stage and not j.get("alone")]
        for a in range(0, len(g), size):
            wall = max(g[a:a + size]) * slowdown
            n = job_sessions(wall)
            kernels += 1
            sessions += n
            hours += wall + n * startup_s / 3600
    return {"kernels": kernels, "sessions": sessions, "session_hours": hours}


def single_sessions(js: list, startup_s: float = STARTUP_S) -> dict:
    return {"kernels": len(js), "sessions": sum(job_sessions(j["hours"]) for j in js),
            "session_hours": session_hours([j["hours"] for j in js], startup_s)}


def need(t: dict, iterations: int, h, K: int, n_css: int = 13, startup_s: float = STARTUP_S,
         reductions=()) -> dict:
    """The confirmatory need (or, with `reductions`, the need left after those steps) in one-run CPU hours
    per block and in Kaggle session hours, the ceiling's unit, for the implemented layout (one-thread jobs
    packed four per session) and for one job per session at the measured four-thread cost."""
    cs = reduce_cells(design_cells(), reductions)
    js = jobs(t, cs, iterations, h, K, n_css)
    blocks = {}
    for j in js:
        for b, v in j["blocks"].items():
            blocks.setdefault(b, {"hours": 0.0})["hours"] += v
    js4 = jobs(t, cs, iterations, h, K, n_css, four_threads=True)
    single = single_sessions(js4, startup_s)
    single["training_hours"] = sum(j["blocks"].get("training, latent arms", 0.0) for j in js4)
    return {"iterations": iterations, "h": h, "K": K, "n_css": n_css, "reductions": list(reductions),
            "blocks": blocks, "total_run_hours": sum(b["hours"] for b in blocks.values()), "jobs": len(js),
            "packed": packed_sessions(js, t.get("pack_slowdown", 1.0), startup_s), "single": single,
            "ladder_reevaluation": ladder_reevaluation(t, cs, h, startup_s)}


def load_inputs(results: str) -> dict:
    """The measured costs: results/timing_ceiling.json (kit after R3, d = 64) where present, the earlier
    kernels otherwise (timing_arms.json at d = 16, timing_concurrency_batch.json), and C+L's two files."""
    rd = lambda f: json.load(open(os.path.join(results, f))) if os.path.exists(os.path.join(results, f)) else None  # noqa: E731
    arms, conc, tc = rd("timing_arms.json"), rd("timing_concurrency_batch.json"), rd("timing_ceiling.json")
    t = {"train": dict(arms["train"]), "step_S": conc["step_S"], "cl_train": rd("timing_cplusl_train.json"),
         "cl_eval": rd("timing_cplusl_eval.json"), "concurrent": conc["concurrent"], "sources": {}}
    t["sources"]["train"] = "timing_arms.json (d = 16)"
    if tc:
        t["train"].update(tc["train"])
    m = measured_h4_ratio(results)                # S's measured h4/h2 training ratio (r8 diagnostic)
    t["h4_measured"] = m
    if h4_multiplier(t["train"], m):
        t["h4_over_h2"] = {"ratio": m["ratio"], "source": m["source"]}
    if tc:
        t["step_S"] = tc["step_S"]
        for k in ("C", "MUSCL-C", "ae", "reference", "step"):
            t[k] = tc[k]
        t["sources"]["train"] = f"timing_ceiling.json (d = {tc['settings']['q']['d']}) for its arms"
        # four threads over one (timing_arms.json, d = 16), for pricing one job per session at four threads
        t["t4_ratio"] = {f"{a}|h{k}": arms["train"][f"{a}|h{k}|t4"]["wall_s_per_iteration"]
                         / arms["train"][f"{a}|h{k}|t1"]["wall_s_per_iteration"]
                         for a in {x.split("|")[0] for x in arms["train"]} for k in (1, 2)
                         if f"{a}|h{k}|t4" in arms["train"]}
        # four one-thread jobs at once: each job's slowdown, the larger of U's and S's (concurrency timing)
        c = conc["concurrent"]
        if c:
            t["pack_slowdown"] = max(sum(c[f"{a}|h2|n4"]["wall_s_per_iteration"]) / 4 / c[f"{a}|h2|n1"]["wall_s_per_iteration"][0]
                                     for a in ("U", "S"))
        ref = rd("timing_reference.json")
        if ref:                                  # the probe timed one point per key: the earlier records stay a floor
            a_max = ref["data_cost_decision"]["system_A_2048_exact_max"]
            nz_b = ref["data_cost_decision"]["N_z_B"]
            b_max = max([r["cpu_s"] for r in ref["records"] if r["system"] == "B" and r["N_z"] == nz_b and r.get("ok")],
                        default=0.0)
            t["reference"] = {k: {**v, "cycle_cpu_s": list(v["cycle_cpu_s"]) + [b_max if k == B_KEY else a_max]}
                              for k, v in t["reference"].items()}
    return t


def conv_factor(results: str) -> float | None:
    """The conv decoder's training time over the MLP's (decoder_diag.json, MOF-303, 60 epochs)."""
    p = os.path.join(results, "decoder_diag", "decoder_diag.json")
    if not os.path.exists(p):
        return None
    rows = [r for r in json.load(open(p))["rows"] if r["key"] == P_KEY and r.get("epochs") == 60]
    m = [r["train_s"] for r in rows if r["decoder"] == "mlp"]
    c = [r["train_s"] for r in rows if r["decoder"] == "conv"]
    return (sum(c) / len(c)) / (sum(m) / len(m)) if m and c else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--iterations", type=int, default=8000)
    ap.add_argument("--n-css", type=int, default=13)
    a = ap.parse_args(argv)
    t = load_inputs(a.results)
    missing = [k for k in ("C", "MUSCL-C", "ae", "reference") if k not in t]
    if missing:
        print(f"not measured yet: {missing} (run the timing kernel, results/timing_ceiling_kernel.py)")
        return None
    print(f"inputs: latent training from {t['sources']['train']}; batched steps, C, MUSCL-C, autoencoders and the "
          "reference from timing_ceiling.json; C+L from timing_cplusl_train.json and timing_cplusl_eval.json")
    print(f"{a.iterations} iterations; {a.n_css} cycles to the cyclic steady state in H6 (assumed); "
          f"{STARTUP_S:.0f} s start-up per Kaggle session (a typical estimate: first log lines at 141 to 317 s)")
    print(f"implemented layout: one-thread jobs packed four per session (kaggle/run_queue.py pack_jobs), each "
          f"member {t.get('pack_slowdown', 1.0):.2f} x slower than alone (timing_concurrency_batch.json, d = 16 "
          "training); alternative: one job per session, latent training at the four-thread cost (timing_arms.json)")
    m = t.get("h4_measured")
    tr = t["train"]
    lin2, lin4 = (_linear_s_per_iteration(tr, "S", k) for k in (2, 4))
    print(f"h = 4 training cost of S: linear model through h = 1 and 2 (timing table) {lin2:.3f} s/iteration at h = 2, "
          f"{lin4:.3f} at h = 4 (ratio {lin4 / lin2:.3f}); 2,000 iterations = {2000 * lin2 / 60:.1f} and "
          f"{2000 * lin4 / 60:.1f} min of training alone")
    if m:
        mm = m["minutes"]
        print(f"  measured (r8 diagnostic, {m['source']}; Kaggle, one thread, lr 3e-4, 8 windows x 20 intervals; each "
              f"run's minutes include 20 checkpoint saves, a 16-trajectory one-cycle validation rollout and an h check): "
              f"S at h = 2 {mm['S@h2']:.1f} min ({m['skipped']['S@h2']} of 2,000 iterations skipped), at h = 4 "
              f"{mm['S@h4']:.1f} min ({m['skipped']['S@h4']} skipped); measured over model {mm['S@h2'] / (2000 * lin2 / 60):.2f} "
              f"at h = 2, {mm['S@h4'] / (2000 * lin4 / 60):.2f} at h = 4; measured h4/h2 {m['ratio']:.3f} = "
              f"{m['ratio'] / (lin4 / lin2):.2f} x the model's")
        if "h4_over_h2" in t:
            print(f"  used: the structured arms' ({', '.join(STRUCTURED)}; U-long at S's) h = 4 training at their h = 2 "
                  f"cost x {m['ratio']:.3f} (measured for S only, carried over to S-L, S-M, S-Pi; a ratio of whole-kernel "
                  "minutes; the h = 2 run's skipped iterations stop before the backward pass, so an upper bound if "
                  "anything); every other arm's training and every rollout step: linear in h (extrapolated)")
        else:
            print(f"  not used: within {H4_MATERIAL:.0%} of the linear model")
    out, rows = {}, []
    for K in (4, 1):
        for label, h in SCENARIOS:          # PREREG 10 chooses h per key; each cell at its key's h
            n = need(t, a.iterations, h, K, a.n_css)
            c = need(t, a.iterations, h, K, a.n_css, reductions=REDUCTION_ORDER)
            out[(label, K)] = (n, c)
            rows.append((label, K, n, c))
            print(f"\n{label} (h = {h}), K = {K} ({n['jobs']} jobs):")
            for name, b in n["blocks"].items():
                v = b["hours"]                              # small blocks (the decoder check) with their digits
                print(f"  {name:38s} {v:8.1f} h" if v >= 0.1 else f"  {name:38s} {v:8.4f} h")
            print(f"  {'total, one-run CPU hours':38s} {n['total_run_hours']:8.1f} h")
            lr = n["ladder_reevaluation"]
            print(f"  {'H3a ladder re-evaluation (contingency)':38s} {lr['session_hours']:8.1f} session hours packed, "
                  f"not in the total (one-run CPU hours: validation sets {lr['levels'][1]:.1f} at fix 1, "
                  f"{lr['levels'][2]:.1f} at fix 2; the test sets under both fixes +{lr['test_sets']:.1f}; "
                  f"{lr['assumptions']})")
            for lay, label in (("packed", "packed four per session"), ("single", "one job per session")):
                print(f"  session hours, {label:24s} {n[lay]['session_hours']:8.1f} h ({n[lay]['sessions']} sessions, "
                      f"{n[lay]['kernels']} kernels); core after every reduction {c[lay]['session_hours']:8.1f} h")
    freeze = CEILING * (1 - FREEZE_MARGIN)
    print(f"\nscenarios, packed four per session, against the ceiling {CEILING:,.0f} session hours and the freeze limit "
          f"{freeze:,.0f} (PREREG 11: at the freeze the need with every reduction applied must fit under the ceiling with "
          f"a margin of {FREEZE_MARGIN:.0%} of the ceiling); the ladder re-evaluation is a contingency, not in the need "
          f"(core + ladder shown against the ceiling)")
    for label, K, n, c in rows:
        p, core, lad = n["packed"]["session_hours"], c["packed"]["session_hours"], c["ladder_reevaluation"]["session_hours"]
        print(f"  scenario {label:42s} K = {K}: need {p:7.1f} h; core {core:7.1f} h "
              f"({'fits' if core <= freeze else 'over'} the freeze limit by {abs(freeze - core):6.1f} h); "
              f"ladder on the core +{lad:6.1f} h (core + ladder {core + lad:7.1f} h, "
              f"{'under' if core + lad <= CEILING else 'over'} the ceiling); ladder on the full need "
              f"+{n['ladder_reevaluation']['session_hours']:.1f} h")
    ae_g = ae_hours(t, [s for s in ae_specs() if s["kind"] == "gate"])
    f = conv_factor(a.results)
    if f:
        print(f"\ncontingency, not in the totals: a conv gate wave (65 autoencoders) at {f:.1f} x the MLP's time "
              f"adds about {ae_g * f:.0f} h of work")
    return out


if __name__ == "__main__":
    main()
