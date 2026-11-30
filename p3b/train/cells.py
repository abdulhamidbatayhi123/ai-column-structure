"""The study's cells, their Kaggle job names, the compute ceiling, and one cell's training and
evaluation (PREREG Section 0 design table, Sections 3, 4, 6 and 11; docs/compute_3B.md Section 3;
Plan 4, Task 4, revised after the plan 4 review).

A cell is (arm, system, material, training size, seed). U+proj and U+F+proj have no cells of their
own: they reuse U's and U+F's trained weights and are evaluated with them (`evaluate_also`). All
learned latent arms of one (system, material, size, seed) share one frozen autoencoder, trained by
its own job. Training saves the weights and evaluates only the validation sets; test sets open per
system and material after H3a's final record, "pass" or "defect" with every fix applied (evaluate_cell; R6 item 6;
the record format is p3b.records').
"""
from __future__ import annotations

import glob
import json
import os
import shutil
from dataclasses import dataclass

import torch

from p3b.latent.data import layout

PRIMARY = ("A", "MOF-303")
REPL = ("A", "Al-fumarate")
SYS_B = ("B", None)

# (arm, [(system, material, size, seeds), ...]), from the PREREG Section 0 design table
DESIGN = [
    ("U", [(*PRIMARY, "full", 5), (*PRIMARY, 32, 5), (*PRIMARY, 16, 3), (*PRIMARY, 64, 3), (*PRIMARY, 128, 3),
           (*REPL, "full", 3), (*REPL, 32, 3), (*SYS_B, "full", 5), (*SYS_B, 32, 5)]),
    ("U+F", [(*PRIMARY, "full", 5), (*PRIMARY, 32, 5), (*REPL, "full", 3), (*REPL, 32, 3),
             (*SYS_B, "full", 5), (*SYS_B, 32, 5)]),
    ("U-long", [(*PRIMARY, "full", 3)]),
    ("P", [(*PRIMARY, "full", 5), (*PRIMARY, 32, 5), (*PRIMARY, 16, 3), (*PRIMARY, 64, 3), (*PRIMARY, 128, 3),
           (*REPL, "full", 3), (*REPL, 32, 3)]),
    ("S", [(*PRIMARY, "full", 5), (*PRIMARY, 32, 5), (*PRIMARY, 16, 3), (*PRIMARY, 64, 3), (*PRIMARY, 128, 3),
           (*REPL, "full", 3), (*REPL, 32, 3), (*SYS_B, "full", 5), (*SYS_B, 32, 5)]),
    ("S-L", [(*PRIMARY, "full", 5), (*PRIMARY, 32, 5), (*SYS_B, "full", 3), (*SYS_B, 32, 3)]),
    ("S-M", [(*PRIMARY, "full", 5)]),
    ("S-Pi", [(*PRIMARY, "full", 5)]),
    ("FNO", [(*PRIMARY, "full", 3), (*PRIMARY, 32, 3)]),
    ("C", [(*PRIMARY, "full", 1), (*REPL, "full", 1), (*SYS_B, "full", 1)]),
    ("C+L", [(*PRIMARY, "full", 3), (*PRIMARY, 32, 3)]),
    ("MUSCL-C", [(*PRIMARY, "full", 1)]),
]
U_PROJ_COLUMNS = {(*PRIMARY, "full"), (*PRIMARY, 32)}

# docs/compute_3B.md Section 3, in order; the descriptive sensitivities are separate jobs (no cells)
REDUCTION_ORDER = ["degraded-data sensitivity", "U-long", "S-Pi", "latent-dimension sensitivity",
                   "autoencoder-loss sensitivity", "MUSCL-C", "sizes 16 and 128 to 2 seeds", "System B S-L"]


@dataclass(frozen=True)
class Cell:
    arm: str
    system: str
    material: str | None
    size: object
    seed: int
    evaluate_also: tuple = ()
    ladder: tuple = ()          # the H3a fixes this cell is trained under (p3b.ladder; retrained arms only)


def cells(ladder: dict | None = None) -> list:
    """The study's cells; `ladder` {key: fixes} (p3b.ladder.from_gate) puts each key's H3a fixes on its retrained
    arms (S, S-M, S-Pi, S-L), which then train under them with their own job names."""
    from p3b.ladder import RETRAINED, check
    from p3b.pilot.rules import pilot_key
    ladder = ladder or {}
    out = []
    for arm, cols in DESIGN:
        for system, material, size, n in cols:
            also = ()
            if arm == "U" and (system, material, size) in U_PROJ_COLUMNS:
                also = ("U+proj",)
            elif arm == "U+F":
                also = ("U+F+proj",)
            fixes = tuple(check(ladder.get(pilot_key(system, material), ()))) if arm in RETRAINED else ()
            out += [Cell(arm, system, material, size, s, also, fixes) for s in range(n)]
    return out


_ARM = {"U": "u", "U+F": "uf", "U-long": "ulong", "P": "p", "S": "s", "S-L": "sl", "S-M": "sm", "S-Pi": "spi",
        "FNO": "fno", "C": "c", "C+L": "cl", "MUSCL-C": "muscl"}
_MAT = {"MOF-303": "-m303", "Al-fumarate": "-alf", None: ""}
_SENS = {"noise": "noise", "d+": "dplus", "aemse": "aemse"}


def base_arm(arm: str) -> str:
    """The arm a cell trains: "S" for "S|noise" (a sensitivity cell), the arm itself otherwise."""
    return arm.split("|")[0]


def sens_kind(arm: str):
    """The sensitivity of a cell ("noise", "d+", "aemse"), None for a design cell."""
    return arm.split("|")[1] if "|" in arm else None


def learned_with_ae(c) -> bool:
    """Whether the cell's arm trains on a shared frozen autoencoder (sensitivity cells by their base arm)."""
    return base_arm(c.arm) in LEARNED_WITH_AE


def job_name(c: Cell) -> str:
    tag = f"-x{len(c.ladder)}" if c.ladder else ""          # retrained under the H3a ladder (p3b.ladder)
    if "|" in c.arm:                                  # a sensitivity cell, e.g. "U|noise"
        base, kind = c.arm.split("|")
        return f"p3b-{_ARM[base]}{_SENS[kind]}-{c.system.lower()}{_MAT[c.material]}-{c.size}-s{c.seed}{tag}"
    return f"p3b-{_ARM[c.arm]}-{c.system.lower()}{_MAT[c.material]}-{c.size}-s{c.seed}{tag}"


def ae_job_name(c: Cell) -> str:
    """The job that trains the autoencoder this cell shares (per system, material, size, seed; a sensitivity's own
    autoencoder per kind and seed, shared by the kind's arms)."""
    kind = sens_kind(c.arm)
    return f"p3b-ae-{c.system.lower()}{_MAT[c.material]}-{c.size}-s{c.seed}" + (f"-{_SENS[kind]}" if kind else "")


SOLVER_ARMS = ("C", "MUSCL-C", "C+L")


def _removed_by(step: str, c: Cell) -> bool:
    if step == "U-long":
        return c.arm == "U-long"
    if step == "S-Pi":
        return c.arm == "S-Pi"
    if step == "MUSCL-C":
        return c.arm == "MUSCL-C"
    if step == "sizes 16 and 128 to 2 seeds":
        return c.size in (16, 128) and c.seed >= 2
    if step == "System B S-L":
        return c.arm == "S-L" and c.system == "B"
    return False                                     # the sensitivities have no cells here




# ---- sensitivities and the ceiling's fixed costs ----------------------------------------------------
def sensitivity_cells(ladder: dict | None = None, choice: dict | None = None) -> list:
    """The descriptive sensitivities (PREREG Section 6) as cells, run on A-primary: degraded data (1 %
    multiplicative noise on the stored fields, size 32; U, U+F, S; 3 seeds; `degraded`), the next passing latent
    dimension (U, U+F, S; full data; 3 seeds; d = decoder_choice's d_next), and the autoencoder loss (R1, R7: U and
    S with a plain-MSE autoencoder of the same d; full data; 3 seeds; always run, its decoder gate recorded).
    Each kind and seed has its own autoencoder job (ae_job_name). `ladder` {key: fixes} puts the key's H3a fixes on
    the S cells, as cells() does for the retrained arms. `choice` (decoder_choice.json): with no passing d above
    the chosen one (d_next None) the latent-dimension sensitivity has no cells (it cannot be produced)."""
    from p3b.ladder import RETRAINED, check
    from p3b.pilot.rules import pilot_key
    key = pilot_key(*PRIMARY)
    fixes = tuple(check((ladder or {}).get(key, ())))
    no_dplus = choice is not None and (choice.get(key) or {}).get("d_next") is None
    out = []

    def add(arm, kind, size):
        lad = fixes if arm in RETRAINED else ()
        return [Cell(f"{arm}|{kind}", *PRIMARY, size, s, (), lad) for s in range(3)]
    for arm in ("U", "U+F", "S"):
        out += add(arm, "noise", 32)
        if not no_dplus:
            out += add(arm, "d+", "full")
    for arm in ("U", "S"):
        out += add(arm, "aemse", "full")
    return out


# ---- degraded data (PREREG 6, descriptive sensitivity) ----------------------------------------------------------
NOISE = 0.01                    # 1 % multiplicative noise on the stored fields
NOISE_SEED = 310_500            # + the cell's seed: one draw per seed, shared by the kind's arms and autoencoder


def _degrade_X(X, system: str, seed: int):
    """X with every stored state channel multiplied by (1 + NOISE z), z standard normal (numpy default_rng(NOISE_SEED
    + seed)), in physical units: system A stores logs (log c, log x, log T and the outlet's), so log(1 + NOISE z) is
    added; system B stores temperatures, which are multiplied."""
    import numpy as np
    z = torch.as_tensor(np.random.default_rng(NOISE_SEED + int(seed)).standard_normal(tuple(X.shape)), dtype=X.dtype)
    return X + torch.log1p(NOISE * z) if system == "A" else X * (1.0 + NOISE * z)


def degraded(ds, seed: int):
    """The training Dataset with 1 % multiplicative noise on its stored state (_degrade_X); times, inputs and the
    reference quantities (W_ref, N_true, E_true) are kept. The input is not modified."""
    import dataclasses
    return dataclasses.replace(ds, X=_degrade_X(ds.X, ds.system, seed))


def _removed_by_sens(step: str, c: Cell) -> bool:
    return (step == "degraded-data sensitivity" and c.arm.endswith("|noise")) or \
        (step == "latent-dimension sensitivity" and c.arm.endswith("|d+")) or \
        (step == "autoencoder-loss sensitivity" and c.arm.endswith("|aemse"))


def apply_reductions(cs: list, steps: list) -> list:
    return [c for c in cs if not any(_removed_by(s, c) or _removed_by_sens(s, c) for s in steps)]


CEILING_H = 1300.0     # Kaggle session hours (PREREG Section 11, revision R2, 2026-11-12; unit defined 2026-11-16)


def plan_reductions(spent_h: float, remaining: list, cost_h: dict, ceiling_h: float = CEILING_H,
                    fixed_h: float = 0.0) -> list:
    """The reduction steps, in order, needed so that spent + fixed costs (autoencoder and H6 jobs)
    + the projected cost of the remaining cells fits under the ceiling; all eight (REDUCTION_ORDER) if even that does
    not fit (the never-reduced core then runs and the excess is reported)."""
    steps = []
    for step in [None] + REDUCTION_ORDER:
        if step is not None:
            steps.append(step)
        if spent_h + fixed_h + sum(cost_h[c] for c in apply_reductions(remaining, steps)) <= ceiling_h:
            return steps
    return steps


def ceiling_status(spent_h: float, remaining: list, cost_h: dict, ceiling_h: float = CEILING_H,
                   fixed_h: float = 0.0) -> dict:
    """plan_reductions with its outcome made explicit (PREREG Section 11, T8 DOC-3): the steps, whether
    spent + fixed + the projected remaining cost fits under the ceiling after them, the projection and the
    excess. A core that alone exceeds the ceiling gives fits False with every step: at the freeze the
    design is then revised; after it the core completes and the excess is reported as a deviation."""
    steps = plan_reductions(spent_h, remaining, cost_h, ceiling_h, fixed_h)
    projected = spent_h + fixed_h + sum(cost_h[c] for c in apply_reductions(remaining, steps))
    return {"steps": steps, "fits": projected <= ceiling_h, "projected_h": float(projected),
            "excess_h": float(max(0.0, projected - ceiling_h))}


# ---- one cell ------------------------------------------------------------------------------------------
DESIGN_NAME = {("A", "MOF-303"): "A_primary", ("A", "Al-fumarate"): "A_replication", ("B", None): "B"}
LEARNED_WITH_AE = ("U", "U+F", "U-long", "P", "S", "S-L", "S-M", "S-Pi")
VALIDATION_SETS = ("validation", "long_validation")
GATED_SETS = ("test", "long_test", "ood")


def _h3a_open(gate: dict, key: str, set_name: str):
    """The final H3a record a test set opens under (p3b.records.h3a_final: "pass", or "defect" with every fix of the
    ladder applied; PREREG 6, R6 item 6); PermissionError otherwise. None for the validation sets (never gated)."""
    if set_name not in GATED_SETS:
        return None
    from p3b.records import h3a_final
    try:
        return h3a_final(gate, key)
    except PermissionError as exc:
        raise PermissionError(f"{exc} (the {set_name} set)") from None


def _physics(system, material, ds):
    from p3b.latent.physics import ColumnPhysics, StorePhysics
    if system == "A":
        from p3b.simulate_a import setup_a
        return ColumnPhysics(setup_a(ds.meta[0]["point"], material, ds.n_cells)[0])
    from p3b.simulate_b import T_AMB, make_store
    return StorePhysics(make_store(ds.n_cells), T_AMB)


def _sha(path) -> str:
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _set_files(data_dir, name):
    from p3b.gates import load_meta
    files = glob.glob(os.path.join(data_dir, name, "*.npz"))
    return sorted(files, key=lambda p: int(load_meta(p)["point"]["index"]))


def _train_files(data_dir: str, size, pool_size: int | None = None) -> tuple:
    """The training files: the whole pool for "full", else its first `size` trajectories by design
    index (nested subsets, p3b.design.train_subset); both checked against the pool."""
    from p3b.gates import load_meta
    files = _set_files(data_dir, "train")
    idx = [int(load_meta(p)["point"]["index"]) for p in files]
    if pool_size is not None and len(files) != pool_size:
        raise ValueError(f"the train pool has {len(files)} trajectories, the design {pool_size}")
    if idx != list(range(len(idx))):
        raise ValueError(f"the train pool is not the design's first trajectories: {idx[:8]}...")
    if size != "full":
        files, idx = files[:int(size)], idx[:int(size)]
    return files, idx


def _pool_size(cell, q):
    if "pool_size" in q:
        return q["pool_size"]
    from p3b.design import SET_SIZES
    return SET_SIZES[(DESIGN_NAME[(cell.system, cell.material)], "train")][0]


def matched_widths(d: int, k: int, system: str, n_cells: int, n_ch: int, n_out: int, width_s: int = 128) -> dict:
    """Widths of U, U+F, P and FNO whose trainable dynamics parameters match S's within +-5 %
    (PREREG Section 4); S, S-L, S-M, S-Pi keep the reference width."""
    from p3b.latent.arms_structured import SDynamics
    from p3b.latent.arms_unstructured import UDynamics, UFDynamics, count_params, match_width
    from p3b.latent.fno import FNO1d
    with torch.device("meta"):
        target = count_params(SDynamics(d, k, None, kappa=1.0, width=width_s))
    w_u = match_width(lambda w: UDynamics(d, k, w), target)
    return {"S": width_s, "S-L": width_s, "S-M": width_s, "S-Pi": width_s, "U": w_u, "U-long": w_u, "P": w_u,
            "U+F": match_width(lambda w: UFDynamics(d, k, w, system), target),
            "FNO": match_width(lambda w: FNO1d(n_cells, n_ch, n_out, k, width=w), target), "_S_params": target}


# ---- the full-data decoder gate (PREREG 4, 5.1; plan 2026-11-11-p3b-full-data-decoder-gate) -------------
D_GRID = (16, 24, 32, 48, 64)


def gate_specs(cs, kind: str, grid=D_GRID) -> list:
    """One gate autoencoder per (system, material, d, seed of the full-data autoencoders) for one decoder kind."""
    seeds = {}
    for c in cs:
        if c.size == "full" and c.arm in LEARNED_WITH_AE:
            seeds.setdefault((c.system, c.material), set()).add(c.seed)
    return [{"name": f"p3b-gate-{system.lower()}{_MAT[material]}-{kind}-d{d}-s{s}", "system": system,
             "material": material, "kind": kind, "d": int(d), "seed": int(s)}
            for (system, material), ss in seeds.items() for d in grid for s in sorted(ss)]


def _cycles_from(ds, first: int):
    """The Dataset restricted to cycles first, first + 1, ... (long validation at cycles 40 to 60: first = 39)."""
    import dataclasses
    kw = {f.name: getattr(ds, f.name) for f in dataclasses.fields(ds)}
    for name in ("X", "raw_inputs", "features", "t", "N_true", "E_true", "W_ref", "wall_abs"):
        if kw[name] is not None:
            kw[name] = kw[name][:, first:]
    return type(ds)(**kw)


def gate_ae(spec: dict, data_dir: str, out_dir: str, css_cycle: int, q: dict | None = None) -> str:
    """Train one full-data autoencoder of the spec and score the decoder gate on validation, and on long
    validation at cycles 40 to 60 when the pilot's cyclic steady state is after cycle 6 (PREREG 5.1).
    Writes gate_<name>.json and the weights; returns the json path."""
    from p3b.latent.autoencoder import decoder_gate, fit_autoencoder, make_autoencoder
    from p3b.latent.data import Standardiser, load_set
    from p3b.pilot.rules import pilot_key
    q = q or {}
    c = Cell("gate", spec["system"], spec["material"], "full", spec["seed"])
    files, _ = _train_files(data_dir, "full", _pool_size(c, q))
    ds = load_set(files)
    n_ch, n_out = layout(c.system)
    std = Standardiser.fit(ds.X, ds.n_cells, n_ch, n_out, features=ds.features)
    torch.manual_seed(c.seed)
    ae = make_autoencoder(spec["kind"], ds.n_cells, n_ch, n_out, int(spec["d"]), width=q.get("ae_width", 256))
    fit_autoencoder(ae, ds, std, _physics(c.system, c.material, ds), epochs=q.get("ae_epochs", 60), seed=c.seed)
    os.makedirs(out_dir, exist_ok=True)
    w = os.path.join(out_dir, f"{spec['name']}.pt")
    torch.save(ae.state_dict(), w)
    del ds
    val = load_set(_set_files(data_dir, "validation"))
    g = decoder_gate(ae, val, std, _physics(c.system, c.material, val))
    res = {**spec, "key": pilot_key(c.system, c.material), "n_train": len(files), "gate": g, "gate_long": None,
           "passed": bool(g["passed"]), "css_cycle": int(css_cycle), "weights_sha256": _sha(w)}
    if css_cycle > 6:
        lv = _cycles_from(load_set(_set_files(data_dir, "long_validation")), q.get("long_from", 39))
        res["gate_long"] = decoder_gate(ae, lv, std, _physics(c.system, c.material, lv))
        res["passed_long"] = bool(res["gate_long"]["passed"])
    path = os.path.join(out_dir, f"gate_{spec['name']}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    return path


def _autoencoder_for(pilot: dict, n_state: int, d: int, n_cells: int, system: str, q: dict):
    """The cell's autoencoder of the kind the pilot recorded for its system and material (PREREG 4)."""
    from p3b.latent.autoencoder import make_autoencoder
    n_ch, n_out = layout(system)
    assert n_state == n_cells * n_ch + n_out, (n_state, n_cells, n_ch, n_out)
    return make_autoencoder(pilot.get("decoder", "mlp"), n_cells, n_ch, n_out, d, width=q.get("ae_width", 256))


def _ae_file(cell) -> str:
    kind = sens_kind(cell.arm)
    return f"ae_{cell.system}_{cell.material}_{cell.size}_s{cell.seed}" + (f"_{_SENS[kind]}" if kind else "") + ".pt"


def _train_set(cell, data_dir: str, q: dict) -> tuple:
    """(training Dataset, design indices) of a cell: the training files (_train_files), degraded for the degraded-data
    sensitivity (the same noise at training, at evaluation and in its autoencoder job)."""
    from p3b.latent.data import load_set
    files, idx = _train_files(data_dir, cell.size, _pool_size(cell, q))
    ds = load_set(files)
    return (degraded(ds, cell.seed) if sens_kind(cell.arm) == "noise" else ds), idx


def train_cell_ae(cell, ds, std, decoder: str, d: int, q: dict | None = None):
    """The cell's shared autoencoder trained on its training Dataset (PREREG 4; R1 loss, or plain MSE, balance weight
    0, for the autoencoder-loss sensitivity). The autoencoder job (kaggle/train_chunk.py --ae) trains it here."""
    from p3b.latent.autoencoder import fit_autoencoder, make_autoencoder
    q = q or {}
    n_ch, n_out = layout(cell.system)
    torch.manual_seed(cell.seed)
    ae = make_autoencoder(decoder, ds.n_cells, n_ch, n_out, int(d), width=q.get("ae_width", 256))
    kw = {"weight": 0.0} if sens_kind(cell.arm) == "aemse" else {}
    fit_autoencoder(ae, ds, std, _physics(cell.system, cell.material, ds), epochs=q.get("ae_epochs", 60),
                    seed=cell.seed, **kw)
    return ae


def ae_gate_record(cell, ae, std, data_dir: str, css_cycle: int, q: dict | None = None) -> dict:
    """The decoder gate (PREREG 5.1) of a cell's autoencoder, scored as the full-data gate scores it (gate_ae): on
    validation, and on long validation at cycles 40 to 60 when the cyclic steady state is after cycle 6.
    {"passed", "gate", "gate_long", "css_cycle", "passed_long"?}; "passed" needs both where both were scored."""
    from p3b.latent.autoencoder import decoder_gate
    from p3b.latent.data import load_set
    q = q or {}
    val = load_set(_set_files(data_dir, "validation"))
    g = decoder_gate(ae, val, std, _physics(cell.system, cell.material, val))
    out = {"gate": g, "gate_long": None, "passed": bool(g["passed"]), "css_cycle": int(css_cycle)}
    if css_cycle > 6:
        lv = _cycles_from(load_set(_set_files(data_dir, "long_validation")), q.get("long_from", 39))
        out["gate_long"] = decoder_gate(ae, lv, std, _physics(cell.system, cell.material, lv))
        out["passed_long"] = bool(out["gate_long"]["passed"])
        out["passed"] = out["passed"] and out["passed_long"]
    return out


def _copy_session(src: str, out_dir: str, names, required=()) -> dict:
    """Copy the named files of an earlier session's output (searched recursively) into out_dir; returns
    {name: the copied source}. A name found more than once is an error (which session would be continued
    is then ambiguous), unless every copy is the same file: the autoencoder sits both in its own job's
    output and in the previous session's (T8 RS-2). A name in `required` must be found (T8 RS-6: a
    continuation without its checkpoint would silently restart from iteration 0)."""
    copied = {}
    for name in names:
        hits = glob.glob(os.path.join(src, "**", name), recursive=True)
        if len(hits) > 1 and len({_sha(h) for h in hits}) > 1:
            raise RuntimeError(f"{name} found {len(hits)} times under {src}, not all the same file")
        if not hits and name in required:
            raise FileNotFoundError(f"{name} not found under {src}: the session to continue is not attached")
        if hits:
            shutil.copy2(hits[0], os.path.join(out_dir, name))
            copied[name] = hits[0]
    return copied


def _cell_fingerprint(cell, pilot: dict, q: dict, iterations: int, ae_meta) -> dict:
    """What every session of a cell must share (T8 RS-5): the job, the kit commit, the pilot values
    (ae_input_root is only where Kaggle mounts the autoencoder), the overrides, the iteration count and
    the autoencoder's SHA-256."""
    from p3b.pilot.pieces import _kit_commit
    from p3b.resume import plain
    return plain({"job": job_name(cell), "kit_commit": _kit_commit(), "iterations": iterations, "q": q,
                  "pilot": {k: v for k, v in pilot.items() if k != "ae_input_root"},
                  "autoencoder_sha256": (ae_meta or {}).get("sha256")})


def _resume_cell(resume_from: str, out_dir: str, ckpt: str, extra=()):
    """The directory holding the earlier session's checkpoint, after copying it (exactly one, required)
    and `extra` into out_dir; None for a first session."""
    if not resume_from:
        return None
    copied = _copy_session(resume_from, out_dir, [os.path.basename(ckpt), *extra],
                           required=(os.path.basename(ckpt),))
    return os.path.dirname(copied[os.path.basename(ckpt)])


def _write_resume(out_dir: str, cell, stopped_at: int, iterations: int, ckpt: str, fingerprint: dict):
    from pathlib import Path
    path = Path(out_dir) / "RESUME.json"
    path.write_text(json.dumps({"job": job_name(cell), "stopped_at": stopped_at, "progress": [int(stopped_at)],
                                "iterations": iterations, "checkpoint": os.path.basename(ckpt),
                                "fingerprint": fingerprint}, indent=1))
    return path


def _trained_meta(cell, root: str) -> dict:
    """The meta of the cell's training results file under `root` (exactly one copy)."""
    hits = glob.glob(os.path.join(str(root), "**", job_name(cell) + ".json"), recursive=True)
    if len(hits) != 1:
        raise (FileNotFoundError if not hits else RuntimeError)(
            f"{job_name(cell)}.json found {len(hits)} times under {root} (expected one)")
    with open(hits[0]) as f:
        return json.load(f)["meta"]


def _find_weights(cell, root: str) -> str:
    """The cell's trained weights under `root` (an evaluation kernel's inputs, or the training output):
    exactly one copy, whose SHA-256 is the one its training results file recorded (T8 RS-3)."""
    def one(name):
        hits = glob.glob(os.path.join(str(root), "**", name), recursive=True)
        if len(hits) != 1:
            raise (FileNotFoundError if not hits else RuntimeError)(
                f"{name} found {len(hits)} times under {root} (expected one)")
        return hits[0]
    wpath = one(_weights_file(cell))
    with open(one(job_name(cell) + ".json")) as f:
        recorded = json.load(f)["meta"]["weights"]["sha256"]
    if _sha(wpath) != recorded:
        raise RuntimeError(f"{wpath}: its sha256 is not the one its training recorded ({recorded[:12]})")
    return wpath


def _load_ae(cell, ae, out_dir, pilot, q, std, ds):
    """The cell's shared autoencoder: from its own autoencoder job (kernel inputs) or out_dir. A
    missing one is an error; only quick test runs may train it here."""
    from p3b.latent.autoencoder import fit_autoencoder
    ae_file = _ae_file(cell)
    root = pilot.get("ae_input_root", "/kaggle/input")
    found = [p for p in [os.path.join(out_dir, ae_file)]
             + glob.glob(os.path.join(root, "*", "**", ae_file), recursive=True) if os.path.exists(p)]
    if found:
        shas = {_sha(p) for p in found}
        if len(shas) > 1:                               # T12 M5: never pick one of several by filesystem order
            raise RuntimeError(f"shared autoencoder {ae_file}: {len(found)} copies with {len(shas)} different "
                               f"contents ({found}); remove the stale ones")
        ae.load_state_dict(torch.load(found[0]))
        return {"file": ae_file, "source": found[0], "sha256": _sha(found[0])}
    if not q or q.get("require_ae"):
        raise FileNotFoundError(f"shared autoencoder {ae_file} not found (its autoencoder job must run first)")
    kw = {"weight": 0.0} if sens_kind(cell.arm) == "aemse" else {}          # the plain-MSE sensitivity (R1)
    fit_autoencoder(ae, ds, std, _physics(cell.system, cell.material, ds), epochs=q.get("ae_epochs", 60),
                    seed=cell.seed, **kw)
    path = os.path.join(out_dir, ae_file)
    torch.save(ae.state_dict(), path)
    return {"file": ae_file, "source": "trained here (quick)", "sha256": _sha(path)}


def _build(cell, pilot, q, ds, out_dir):
    """(Arm, evaluate-also arms, meta parts) for a learned cell, with the autoencoder loaded."""
    from p3b.latent.arms_structured import SDynamics, SLDynamics
    from p3b.latent.arms_unstructured import UDynamics, UFDynamics
    from p3b.latent.data import Standardiser
    from p3b.latent.fno import FNO1d
    from p3b.latent.functionals import LatentFunctionals
    from p3b.train.trainer import Arm, TermsStandardiser, time_scale
    A = cell.system == "A"
    n_ch, n_out = layout(cell.system)
    nc, n_state, k = ds.n_cells, ds.X.shape[-1], ds.features.shape[-1]
    std = Standardiser.fit(ds.X, nc, n_ch, n_out, features=ds.features)
    d = int(pilot["d"])
    widths = ({a: q["width"] for a in ("U", "U-long", "P", "U+F", "FNO", "S", "S-L", "S-M", "S-Pi")}
              if "width" in q else matched_widths(d, k, cell.system, nc, n_ch, n_out))
    base = base_arm(cell.arm)                     # a sensitivity cell trains its base arm (PREREG 6)
    width = widths[base]
    kind = "U" if base == "U-long" else base
    from p3b.ladder import config as ladder_config
    lad = ladder_config(base, cell.ladder, pilot.get("h_steps"), pilot.get("kappa"))   # the cell's own fixes
    phys = _physics(cell.system, cell.material, ds)
    ae_meta, ae, lf, terms = None, None, None, None
    torch.manual_seed(cell.seed)
    if kind != "FNO":
        ae = _autoencoder_for(pilot, n_state, d, nc, cell.system, q)
        ae_meta = _load_ae(cell, ae, out_dir, pilot, q, std, ds)
        lf = LatentFunctionals(ae.decode, std, phys, cell.system, nc)
    ts = time_scale(ds)
    torch.manual_seed(cell.seed)
    if kind in ("U", "P"):
        dyn = UDynamics(d, k, width, time_scale=ts)
    elif kind == "U+F":
        dyn = UFDynamics(d, k, width, cell.system, time_scale=ts)
        terms = TermsStandardiser.fit(lf, ae, std, ds)
    elif kind in ("S", "S-M", "S-Pi"):
        dyn = SDynamics(d, k, lf, kappa=lad["kappa"], width=width, metriplectic=kind != "S-M",
                        port_projection=kind != "S-Pi", time_scale=ts)
    elif kind == "S-L":
        dyn = SLDynamics(d, k, lf, kappa=lad["kappa"], width=width, time_scale=ts)
    elif kind == "FNO":
        dyn = FNO1d(nc, n_ch, n_out, k, width=width)
    else:
        raise ValueError(f"unknown arm {cell.arm!r}")
    arm = Arm(kind, dyn, ae, std, lf, terms=terms, integrator=lad["integrator"])
    meta = {"autoencoder": ae_meta, "time_scale": ts, "width": width, "ladder": lad,
            "widths_matched_to_S_params": widths.get("_S_params")}
    return arm, phys, terms, meta


def _weights_file(cell):
    return job_name(cell) + "_weights.pt"


def train_cell(cell: Cell, data_dir: str, out_dir: str, pilot: dict, quick: dict | None = None,
               deadline: float | None = None, resume_from: str | None = None):
    """Train the cell, save its weights (and sha256), and evaluate it on the validation sets only
    (validation, long validation: H3a is checked there before any test set is opened). Writes
    out_dir/<job name>.json and returns its path.

    Sessions: past `deadline` (time.monotonic()) training checkpoints and stops, and out_dir/RESUME.json
    is written and returned instead. `resume_from`: an earlier session's output (searched recursively,
    as Kaggle mounts it), whose checkpoint (required) and autoencoder are copied in and continued, after
    the RESUME.json beside the checkpoint showed the same run fingerprint (stage, kit, configuration and
    autoencoder; T8 RS-5)."""
    from pathlib import Path

    from p3b.eval.evaluate import write_results
    from p3b.resume import check_resume
    from p3b.train.trainer import TrainConfig, train
    q = quick or {}
    os.makedirs(out_dir, exist_ok=True)
    if cell.arm in SOLVER_ARMS:
        return _solver_cell(cell, data_dir, out_dir, pilot, q, VALIDATION_SETS, train=True, deadline=deadline,
                            resume_from=resume_from)
    ckpt = os.path.join(out_dir, job_name(cell) + "_ckpt.pt")
    prev = _resume_cell(resume_from, out_dir, ckpt, [_ae_file(cell)])
    ds, train_idx = _train_set(cell, data_dir, q)
    arm, phys, terms, meta = _build(cell, pilot, q, ds, out_dir)
    if cell.arm == "U-long":
        if "iterations_ulong" not in pilot:
            raise KeyError("iterations_ulong (S's measured wall-clock) is required for U-long")
        iters = pilot["iterations_ulong"]
    else:
        iters = pilot["iterations"]
    fp = _cell_fingerprint(cell, pilot, q, iters, meta["autoencoder"])
    if prev is not None:
        check_resume(prev, fp)
    hist = train(arm, ds, TrainConfig(lr=pilot["lr"][base_arm(cell.arm)], iterations=iters, seed=cell.seed,
                                      h_steps=meta["ladder"]["h_steps"], n_windows=q.get("n_windows", 8),
                                      n_steps=q.get("n_steps", 20), checkpoint=ckpt, deadline=deadline))
    if "stopped_at" in hist:                                   # the session ends; a later one resumes
        return _write_resume(out_dir, cell, hist["stopped_at"], iters, ckpt, fp)
    wpath = os.path.join(out_dir, _weights_file(cell))
    torch.save(arm.dyn.state_dict(), wpath)
    rows = _evaluate_sets(cell, arm, phys, terms, data_dir, pilot, q, VALIDATION_SETS)
    _sensitivity_meta(cell, arm, data_dir, pilot, q, meta, rows)
    meta.update({"arm": cell.arm, "system": cell.system, "material": cell.material, "size": cell.size,
                 "seed": cell.seed, "params": hist["params"], "pilot": pilot, "iterations": iters,
                 "resumed_from": hist.get("resumed_from"),
                 "train_loss_last": hist["loss"][-1] if hist["loss"] else None,
                 "train_skipped": hist["skipped"], "train_skipped_grad": hist["skipped_grad"],
                 "train_cpu_s": hist["wall_s"], "flags": hist["flags"], "train_indices": train_idx,
                 "weights": {"file": _weights_file(cell), "sha256": _sha(wpath)}})
    path = os.path.join(out_dir, job_name(cell) + ".json")
    write_results(path, rows, meta)
    return Path(path)


def _sensitivity_meta(cell, arm, data_dir, pilot, q, meta, rows, trained_meta=None) -> None:
    """What a sensitivity cell records (PREREG 6; R7): the degraded-data cell its noise; the plain-MSE autoencoder
    cell its autoencoder's decoder-gate outcome, in the meta ("ae_gate") and on every row ("ae_gate_passed"), scored
    at training and copied from the training results file at evaluation (`trained_meta`)."""
    kind = sens_kind(cell.arm)
    if kind == "noise":
        meta["degraded"] = {"noise": NOISE, "seed": NOISE_SEED + cell.seed}
    elif kind == "aemse":
        g = (trained_meta or {}).get("ae_gate")
        if g is None:
            g = ae_gate_record(cell, arm.ae, arm.std, data_dir, int(pilot["css"]), q)
        meta["ae_gate"] = g
        for r in rows:
            r["ae_gate_passed"] = bool(g["passed"])


def _evaluate_sets(cell, arm, phys, terms, data_dir, pilot, q, sets):
    from p3b.eval.evaluate import evaluate
    from p3b.gates import load_meta
    from p3b.latent.data import load_set
    from p3b.train.trainer import Arm
    rows = []
    for set_name in sets:
        files = _set_files(data_dir, set_name)
        if not files:
            continue
        ds = load_set(files)
        n_cycles = q.get("n_cycles", ds.X.shape[1])
        for name in (cell.arm,) + tuple(cell.evaluate_also):
            ev_kind = {"U+proj": "U+proj", "U+F+proj": "U+F+proj"}.get(name, arm.kind)
            lad = _ladder_of(cell, name, pilot)
            ev = Arm(ev_kind, arm.dyn, arm.ae, arm.std, arm.lf, terms=terms, integrator=lad["integrator"])
            for r in evaluate(ev, ds, phys, n_cycles, lad["h_steps"], pilot["floors"], pilot["tau_S"], cell.seed,
                              tau_S_alt=pilot.get("tau_S_alt")):
                r.update(arm=name, set=set_name, design_index=int(load_meta(files[r["trajectory"]])["point"]["index"]),
                         ladder=lad)
                rows.append(r)
    return rows


def _ladder_of(cell, name: str, pilot: dict) -> dict:
    """The ladder config of an evaluated arm: a retrained arm its cell's fixes, U+proj and U+F+proj the fixes in
    pilot["ladder"] (the H3a record's at evaluation), every other arm none (p3b.ladder.config)."""
    from p3b.ladder import RETRAINED
    from p3b.ladder import config as ladder_config
    name = base_arm(name)                         # a sensitivity cell is evaluated as its base arm
    fixes = cell.ladder if name in RETRAINED else pilot.get("ladder", ())
    return ladder_config(name, fixes, pilot["h_steps"], pilot.get("kappa"))


def _under_record(cell, pilot: dict, h3a, root: str | None):
    """The pilot of a test-set evaluation: pilot["ladder"] set to the final H3a record's fixes; PermissionError when
    a retrained arm's own fixes (and those its training results file recorded) differ from the record's (review M1)."""
    from p3b.ladder import RETRAINED
    if h3a is None:
        return pilot
    fixes = list(h3a["fixes"] or [])
    if base_arm(cell.arm) in RETRAINED:
        trained = list(cell.ladder)
        if root is not None:
            hits = glob.glob(os.path.join(str(root), "**", job_name(cell) + ".json"), recursive=True)
            if hits:
                with open(hits[0]) as f:
                    trained = list((json.load(f)["meta"].get("ladder") or {}).get("fixes", trained))
        if trained != fixes or list(cell.ladder) != fixes:
            raise PermissionError(f"H3a: the record's fixes {fixes} differ from the ladder {list(cell.ladder)} "
                                  f"(trained: {trained}) of {job_name(cell)}: retrain it under the record's fixes")
    return dict(pilot, ladder=fixes)


def evaluate_cell(cell: Cell, set_name: str, data_dir: str, out_dir: str, pilot: dict, gate: dict,
                  quick: dict | None = None, weights_from: str | None = None):
    """Evaluate a trained cell (its saved weights) on one named set. Test sets (test, long test,
    OOD) open only after H3a's final record for the cell's system and material (`gate`, h3a_gate.json:
    "pass", or "defect" once every fix of the ladder was applied; p3b.records.h3a_final, R6 item 6);
    otherwise PermissionError. The record is stored in the meta ("h3a"). Writes out_dir/<job name>_<set>.json.
    The weights are found under `weights_from` (an evaluation kernel's inputs, where its training
    kernel's output is mounted; out_dir when not given): exactly one copy, with the SHA-256 its
    training results file recorded (T8 RS-3)."""
    from pathlib import Path

    from p3b.eval.evaluate import write_results
    from p3b.pilot.rules import pilot_key
    q = quick or {}
    key = pilot_key(cell.system, cell.material)
    h3a = _h3a_open(gate, key, set_name)
    if cell.arm in SOLVER_ARMS:
        return _solver_cell(cell, data_dir, out_dir, pilot, q, (set_name,), train=False, weights_from=weights_from,
                            h3a=h3a)
    pilot = _under_record(cell, pilot, h3a, weights_from or out_dir)
    wpath = _find_weights(cell, weights_from or out_dir)
    ds, _ = _train_set(cell, data_dir, q)
    arm, phys, terms, meta = _build(cell, pilot, q, ds, out_dir)
    arm.dyn.load_state_dict(torch.load(wpath))
    rows = _evaluate_sets(cell, arm, phys, terms, data_dir, pilot, q, (set_name,))
    if sens_kind(cell.arm):
        _sensitivity_meta(cell, arm, data_dir, pilot, q, meta, rows, _trained_meta(cell, weights_from or out_dir))
    meta.update({"arm": cell.arm, "system": cell.system, "material": cell.material, "size": cell.size,
                 "seed": cell.seed, "set": set_name, "pilot": pilot, "h3a": h3a,
                 "weights": {"file": _weights_file(cell), "sha256": _sha(wpath)}})
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{job_name(cell)}_{set_name}.json")
    write_results(path, rows, meta)
    return Path(path)


def floor_cell(cell: Cell, set_name: str, data_dir: str, out_dir: str, pilot: dict, gate: dict,
               quick: dict | None = None):
    """The decoder-only floor (PREREG 6, R1; p3b.eval.floor) of the study autoencoder `cell` uses (its
    system, material, size and seed) on one test set: the round-trip floor and the projected floor, with the
    LatentFunctionals the projected arms build, the pilot's h_steps, floors and tau_S. The autoencoder comes
    from its own job (kernel inputs, `ae_input_root`) and is never trained here, quick runs included. Test
    sets open only after H3a's final record, as in evaluate_cell. Writes out_dir/<autoencoder job>_floor_<set>.json."""
    from pathlib import Path

    from p3b.eval.floor import decoder_floor, write_floor
    from p3b.latent.data import Standardiser, load_set
    from p3b.latent.functionals import LatentFunctionals
    from p3b.pilot.rules import pilot_key
    q = dict(quick or {}, require_ae=True)
    key = pilot_key(cell.system, cell.material)
    h3a = _h3a_open(gate, key, set_name)
    files = _set_files(data_dir, set_name)
    if not files:
        raise FileNotFoundError(f"no {set_name} trajectories under {data_dir}")
    n_ch, n_out = layout(cell.system)
    train_files, _ = _train_files(data_dir, cell.size, _pool_size(cell, q))
    train = load_set(train_files)
    std = Standardiser.fit(train.X, train.n_cells, n_ch, n_out, features=train.features)   # as _build
    torch.manual_seed(cell.seed)
    ae = _autoencoder_for(pilot, train.X.shape[-1], int(pilot["d"]), train.n_cells, cell.system, q)
    ae_meta = _load_ae(cell, ae, out_dir, pilot, q, std, train)
    phys = _physics(cell.system, cell.material, train)
    lf = LatentFunctionals(ae.decode, std, phys, cell.system, train.n_cells)
    ds = load_set(files)
    n_cycles = q.get("n_cycles", ds.X.shape[1])
    from p3b.ladder import config as ladder_config
    lad = ladder_config("U+proj", (h3a or {}).get("fixes") or pilot.get("ladder", ()), pilot["h_steps"],
                        pilot.get("kappa"))                                  # the projected floor is U+proj's step
    both = decoder_floor(ae, std, lf, ds, phys, n_cycles, lad["h_steps"], pilot["floors"], pilot["tau_S"],
                         seed=cell.seed, integrator=lad["integrator"])
    from p3b.gates import load_meta
    for rows in both.values():
        for r in rows:
            r.update(set=set_name, design_index=int(load_meta(files[r["trajectory"]])["point"]["index"]))
    meta = {"autoencoder": ae_meta, "autoencoder_job": ae_job_name(cell), "system": cell.system,
            "material": cell.material, "size": cell.size, "seed": cell.seed, "set": set_name, "pilot": pilot,
            "n_cycles": n_cycles, "h3a": h3a, "ladder": lad}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{ae_job_name(cell)}_floor_{set_name}.json")
    write_floor(path, both, meta)
    return Path(path)


def _solver_cell(cell, data_dir, out_dir, pilot, q, sets, train: bool, deadline: float | None = None,
                 resume_from: str | None = None, weights_from: str | None = None, h3a: dict | None = None):
    """C (16-128 cells) and MUSCL-C (32, 64): deterministic runs on each set's trajectories. C+L:
    trained once (multipliers saved first), then rolled out like C. A run that fails in cycle k keeps
    its cycles before k and is capped from cycle k on (PREREG 5; nothing is kept when k = 1), never
    a lost cell; each row carries the failure's reason (failure_reason, None if it finished), and the
    meta carries C+L's rollout report per set (failures, batch fallbacks, full-Newton retries) and its
    training's skipped-iteration reasons. C+L's training spans sessions like train_cell's: past
    `deadline` it checkpoints and RESUME.json is returned; `resume_from` continues it (checkpoint
    required, same run fingerprint). Evaluation (train=False) finds the multipliers under
    `weights_from` as evaluate_cell does."""
    from pathlib import Path

    from p3b.eval.evaluate import evaluate_files, write_results
    from p3b.gates import load_meta
    from p3b.latent.data import load_set
    from p3b.resume import check_resume
    from p3b.solvers.c_plus_l import Multipliers
    from p3b.solvers.coarse import run_c
    meta_extra = {}
    mult = None
    if cell.arm == "C+L":
        from p3b.train.cplusl import train_cplusl
        mfile = os.path.join(out_dir, _weights_file(cell))
        torch.manual_seed(cell.seed)
        mult = Multipliers(n_out=3)
        if train:
            ckpt = os.path.join(out_dir, job_name(cell) + "_ckpt.pt")
            fp = _cell_fingerprint(cell, pilot, q, pilot["iterations"], None)
            prev = _resume_cell(resume_from, out_dir, ckpt)
            if prev is not None:
                check_resume(prev, fp)
            train_files, train_idx = _train_files(data_dir, cell.size, _pool_size(cell, q))
            hist = train_cplusl(mult, load_set(train_files), cell.material, n_coarse=q.get("n_coarse", 32),
                                lr=pilot["lr"]["C+L"], iterations=pilot["iterations"], seed=cell.seed,
                                n_windows=q.get("n_windows", 8), n_steps=q.get("n_steps", 20), K=pilot["K"],
                                checkpoint=ckpt, deadline=deadline)
            if "stopped_at" in hist:                               # the session ends; a later one resumes
                return _write_resume(out_dir, cell, hist["stopped_at"], pilot["iterations"], ckpt, fp)
            torch.save(mult.state_dict(), mfile)                 # saved before any rollout can fail
            meta_extra = {"train_indices": train_idx, "train_skipped": hist["skipped"],
                          "resumed_from": hist.get("resumed_from"),
                          "train_skipped_grad": hist["skipped_grad"],
                          "train_newton_failures": hist.get("newton_failures", []),
                          "train_full_newton_retries": hist.get("full_newton_retries", 0),
                          "params": sum(p.numel() for p in mult.parameters()),
                          "weights": {"file": os.path.basename(mfile), "sha256": _sha(mfile)}}
        else:
            mfile = _find_weights(cell, weights_from or out_dir)
            mult.load_state_dict(torch.load(mfile))
            meta_extra = {"weights": {"file": os.path.basename(mfile), "sha256": _sha(mfile)}}
    rows = []
    tmp = os.path.join(out_dir, job_name(cell) + "_files")
    os.makedirs(tmp, exist_ok=True)
    for set_name in sets:
        files = _set_files(data_dir, set_name)
        if not files:
            continue
        ds = load_set(files)
        phys = _physics(cell.system, cell.material, ds)
        nc, ns = ds.n_cells, ds.X.shape[2]
        points = [load_meta(p)["point"] for p in files]
        by_arm, why = {}, {}                                      # why: (arm, trajectory) -> failure reason
        if cell.arm in ("C", "MUSCL-C"):
            for g in q.get("grids", [16, 32, 64, 128] if cell.arm == "C" else [32, 64]):
                paths = []
                for j, pt in enumerate(points):
                    p = os.path.join(tmp, f"{set_name}_{cell.arm}_{g}_{j}.npz")
                    res = run_c(cell.system, pt, cell.material, N_c=g, path=p, n_snap=ns, n_target=nc,
                                muscl=cell.arm == "MUSCL-C", keep_partial=True)
                    paths.append(p if res.ok or res.partial else None)
                    if not res.ok:
                        why[(f"{cell.arm}@{g}", j)] = res.message
                by_arm[f"{cell.arm}@{g}"] = paths
        else:
            from p3b.train.cplusl import rollout_cplusl_each
            report = {}
            by_arm["C+L"] = rollout_cplusl_each(mult, points, cell.material, q.get("n_coarse", 32), nc, ns, pilot["K"],
                                                [os.path.join(tmp, f"{set_name}_CL_{j}.npz") for j in range(len(points))],
                                                report=report)
            for j, f in report["failures"].items():
                why[("C+L", j)] = f["reason"]
            meta_extra.setdefault("rollout_report", {})[set_name] = report
        n_cycles = q.get("n_cycles", ds.X.shape[1])
        for r in evaluate_files(by_arm, ds, phys, n_cycles, cell.seed, pilot.get("floors"), pilot.get("tau_S"),
                                tau_S_alt=pilot.get("tau_S_alt")):
            r.update(set=set_name, design_index=int(points[r["trajectory"]]["index"]),
                     failure_reason=why.get((r["arm"], r["trajectory"])))
            rows.append(r)
    meta = {"arm": cell.arm, "system": cell.system, "material": cell.material, "size": cell.size,
            "seed": cell.seed, "pilot": pilot, "sets": list(sets), **meta_extra}
    if not train:
        meta["h3a"] = h3a                                     # the H3a record a test set was opened under
    suffix = "" if train else "_" + "_".join(sets)
    path = os.path.join(out_dir, job_name(cell) + suffix + ".json")
    write_results(path, rows, meta)
    return Path(path)


# ---- H5's decoder check on the OOD set (R6 item 8) and the cost of every arm (R6 item 11) ----------------
def decoder_ood_cell(cell: Cell, data_dir: str, out_dir: str, pilot: dict, gate: dict, quick: dict | None = None):
    """Every criterion of PREREG 5.1 (p3b.latent.autoencoder.decoder_gate, the function gate_ae scores) on the OOD
    set with the study autoencoder `cell` uses (its system, material and seed; full data), loaded from its own job,
    never trained here. The OOD set opens only after H3a's final record, as in evaluate_cell. Writes
    out_dir/<autoencoder job>_decoder_gate_ood.json: {"key", "system", "material", "seed", "set": "ood", "n_traj",
    "autoencoder_job", "autoencoder", "h3a", "commit", "gate": <decoder_gate dict>}; p3b.records merges the seeds
    into decoder_gate_ood.json."""
    from pathlib import Path

    from p3b.latent.autoencoder import decoder_gate
    from p3b.latent.data import Standardiser, load_set
    from p3b.pilot.rules import pilot_key
    from p3b.provenance import git_commit
    from p3b.records import _atomic_json
    if cell.size != "full":
        raise ValueError(f"the decoder check uses the full-data study autoencoders, not size {cell.size}")
    q = dict(quick or {}, require_ae=True)
    key = pilot_key(cell.system, cell.material)
    h3a = _h3a_open(gate, key, "ood")
    files = _set_files(data_dir, "ood")
    if not files:
        raise FileNotFoundError(f"no ood trajectories under {data_dir}")
    n_ch, n_out = layout(cell.system)
    train_files, _ = _train_files(data_dir, cell.size, _pool_size(cell, q))
    train = load_set(train_files)
    std = Standardiser.fit(train.X, train.n_cells, n_ch, n_out, features=train.features)   # as _build
    torch.manual_seed(cell.seed)
    ae = _autoencoder_for(pilot, train.X.shape[-1], int(pilot["d"]), train.n_cells, cell.system, q)
    ae_meta = _load_ae(cell, ae, out_dir, pilot, q, std, train)
    del train
    ds = load_set(files)
    g = decoder_gate(ae, ds, std, _physics(cell.system, cell.material, ds))
    res = {"key": key, "system": cell.system, "material": cell.material, "seed": cell.seed, "set": "ood",
           "n_traj": len(files), "autoencoder_job": ae_job_name(cell), "autoencoder": ae_meta, "h3a": h3a,
           "commit": git_commit(), "gate": g}
    path = os.path.join(out_dir, f"{ae_job_name(cell)}_decoder_gate_ood.json")
    _atomic_json(path, res)
    return Path(path)


def _run_c_one(system, point, material, N_c, n_snap, n_target, muscl):
    """One C or MUSCL-C trajectory as evaluated (mapped onto the reference cells), not stored; module level, so
    picklable for the process pool."""
    from p3b.solvers.coarse import run_c
    run_c(system, point, material, N_c=N_c, path=None, n_snap=n_snap, n_target=n_target, muscl=muscl)


def _run_cl_one(state, point, material, n_coarse, n_target, n_snap, K):
    """One C+L trajectory with the trained multipliers, alone in its process (module level: picklable); a failed
    solve is charged its CPU time like a finished one."""
    import tempfile

    from p3b.solvers.c_plus_l import SOLVER_FAILURES, Multipliers
    from p3b.train.cplusl import rollout_cplusl_to_files
    mult = Multipliers(n_out=3)
    mult.load_state_dict(state)
    with tempfile.TemporaryDirectory() as d:
        try:
            rollout_cplusl_to_files(mult, [point], material, n_coarse, n_target, n_snap, K,
                                    paths=[os.path.join(d, "cl.npz")], keep_partial=True)
        except SOLVER_FAILURES:
            pass


def cost_cell(cell: Cell, data_dir: str, out_dir: str, pilot: dict, gate: dict, quick: dict | None = None,
              weights_from: str | None = None):
    """Latency and batched throughput (PREREG 5, Cost; R6 item 11) of the cell's arm, and of its evaluate-also arms
    (U+proj, U+F+proj) or of each grid (C, MUSCL-C), with p3b.eval.cost on the long test's first 48 trajectories
    over their stored cycles: learned arms batch them in one tensor (cost.throughput), the solver arms run one
    trajectory per process (cost.parallel_throughput, the summed CPU time charged); latency on trajectory 0 at
    batch 1. Meant for one full-data seed-0 cell per arm, alone in a Kaggle session on 4 threads, with the kernel
    holding the cell's final weights mounted under `weights_from`. The long test opens only after H3a's final
    record. Writes out_dir/<job name>_cost.json: {"key", "arm", "system", "material", "set": "long_test", "n_traj",
    "n_cycles", "threads", "workers", "h3a", "commit", "cost": {"<arm or C@grid>": {"throughput", "latency"}}};
    p3b.records merges the jobs into cost.json."""
    import functools
    from pathlib import Path

    from p3b.eval import cost as co
    from p3b.eval import rollout as ro
    from p3b.gates import load_meta
    from p3b.latent.data import load_set
    from p3b.pilot.rules import pilot_key
    from p3b.provenance import git_commit
    from p3b.records import _atomic_json
    from p3b.train.trainer import Arm
    q = quick or {}
    key = pilot_key(cell.system, cell.material)
    h3a = _h3a_open(gate, key, "long_test")
    files = _set_files(data_dir, "long_test")[:ro.BATCH]
    if not files:
        raise FileNotFoundError(f"no long_test trajectories under {data_dir}")
    workers = q.get("cost_workers", co.THREADS)
    costs, ladders = {}, {}
    if cell.arm in SOLVER_ARMS:
        first = load_set(files[:1])
        ns, nc = first.X.shape[2], first.n_cells
        del first
        points = [load_meta(p)["point"] for p in files]
        n_cycles = int(points[0]["n_cycles"])
        if cell.arm == "C+L":
            state = torch.load(_find_weights(cell, weights_from or out_dir))
            arms = {"C+L": [functools.partial(_run_cl_one, state, pt, cell.material, q.get("n_coarse", 32), nc, ns,
                                              pilot["K"]) for pt in points]}
        else:
            grids = q.get("grids", [16, 32, 64, 128] if cell.arm == "C" else [32, 64])
            arms = {f"{cell.arm}@{g}": [functools.partial(_run_c_one, cell.system, pt, cell.material, g, ns, nc,
                                                          cell.arm == "MUSCL-C") for pt in points] for g in grids}
        for name, runs in arms.items():
            thr, _ = co.parallel_throughput(runs, len(runs), n_cycles, workers=workers)
            costs[name] = {"throughput": float(thr), "latency": float(co.latency(runs[0], n_cycles))}
    else:
        pilot = _under_record(cell, pilot, h3a, weights_from or out_dir)
        wpath = _find_weights(cell, weights_from or out_dir)
        train_files, _ = _train_files(data_dir, cell.size, _pool_size(cell, q))
        train = load_set(train_files)
        arm, _, terms, _ = _build(cell, pilot, q, train, out_dir)
        del train
        arm.dyn.load_state_dict(torch.load(wpath))
        ds = load_set(files)
        n_cycles = q.get("n_cycles", ds.X.shape[1])
        for name in (cell.arm,) + tuple(cell.evaluate_also):
            ev_kind = {"U+proj": "U+proj", "U+F+proj": "U+F+proj"}.get(name, arm.kind)
            lad = ladders[name] = _ladder_of(cell, name, pilot)
            h = lad["h_steps"]
            ev = Arm(ev_kind, arm.dyn, arm.ae, arm.std, arm.lf, terms=terms, integrator=lad["integrator"])
            thr = co.throughput(lambda: ro.rollouts(ev, ds, n_cycles, h, batch=len(files)), len(files), n_cycles)
            lat = co.latency(lambda: ro.rollout(ev, ds, 0, n_cycles, h), n_cycles)
            costs[name] = {"throughput": float(thr), "latency": float(lat)}
    res = {"key": key, "arm": cell.arm, "system": cell.system, "material": cell.material, "set": "long_test",
           "n_traj": len(files), "n_cycles": int(n_cycles), "threads": co.THREADS,
           "workers": workers if cell.arm in SOLVER_ARMS else None, "h3a": h3a, "commit": git_commit(), "cost": costs,
           "ladder": ladders or None}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{job_name(cell)}_cost.json")
    _atomic_json(path, res)
    return Path(path)
