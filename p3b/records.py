"""The records the confirmatory analysis (p3b/stats/analysis.py) reads beside the per-cell result files (PREREG
Section 6, Analysis specification, pre-freeze revision R6; docs/freeze_decisions_3B.md 1e). Each format is defined
here, with its writer; scripts/records.py writes each from the command line. key: p3b.pilot.rules.pilot_key
("A_MOF-303", "A_Al-fumarate", "B").

h3a_gate.json (R6 item 6; read by kaggle/train_chunk.py --gate, cells.evaluate_cell / floor_cell and the analysis):

    {"<key>": "pass" | {"record": "pass" | "defect" | "pending", "fixes": [<fix>, ...]}, ...}

  fixes: the fixes of the H3a ladder (PREREG 6, H3a; H3A_LADDER) applied to every projected arm, in the ladder's
  order. A record is FINAL, and the key's test sets open, when it is a bare "pass" (no fix) or a dict "pass" or
  "defect"; a dict record must list its fixes as a prefix of the ladder, and a "defect" the whole ladder (R6: a
  defect is final once every fix has been applied; a bare "defect" lists no fixes and is refused, review M2).
  Anything else (no record, "pending", a defect with a fix still to apply, a fix outside the ladder or out of
  order) keeps the test sets closed. write_h3a_gate (scripts/records.py h3a) writes the dict form.

reference_gate.json (R6 item 5; scripts/check_reference_gate.py --record):

    {"<key>": "pass" | {"result": "fail", "criterion": "<failed criteria, comma-separated>"}}

decoder_gate_ood.json (R6 item 8; merge_decoder_gate_ood): {"<key>": [<decoder_gate dict>, ...]}, one gate dict of
  p3b.latent.autoencoder.decoder_gate (the format of cells.gate_ae's "gate") per full-data study autoencoder, in
  seed order.

cost.json and cost_latency.json (R6 item 11; merge_cost): {"<key>": {"<arm>": float}}, arm as in the result rows
  (U, U+proj, U+F, U+F+proj, U-long, P, S, S-L, S-M, S-Pi, FNO, C+L) or a solver grid ("C@16".."C@128", "MUSCL-C@32",
  "MUSCL-C@64"); cost.json holds the batched throughput (trajectory-cycles per CPU-second at batch 48),
  cost_latency.json the latency (CPU-seconds per simulated cycle at batch 1).

contingency.json (R6 item 14; contingency_record): {"steps": [int, ...]}, the PREREG 2 data-cost contingency steps
  applied (1 N_z halved, 2 long tests cut to 40 cycles, 3 train pools cut to 192, 4 the replication's long test cut
  to 24), a prefix of 1-4, default {"steps": []}; with step 1 also "halvings" (1 or 2: N_z halved once or twice, the
  same for every system), and "note" if given. study_nz gives each system's fine grid.
"""
from __future__ import annotations

import json
import os

# PREREG 6, H3a, in order; both fixes are rollout-only (R7, author's decision 4: kappa x 10 dropped, no retraining)
H3A_LADDER = ("halve h", "discrete-gradient integrator")


def _atomic_json(path, obj) -> None:
    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _load_json(p) -> dict:
    with open(p) as f:
        return json.load(f)


# ---- H3a ------------------------------------------------------------------------------------------------
def h3a_final(gate: dict, key: str) -> dict:
    """The key's final H3a record as {"record", "fixes"} (a bare "pass": fixes []);
    PermissionError (the test sets stay closed) unless the record is final as the module docstring defines."""
    value = gate.get(key)
    if value is None:
        raise PermissionError(f"H3a: no H3a record for {key}: its test sets stay closed")
    if value == "pass":
        return {"record": "pass", "fixes": []}
    if value == "defect":
        raise PermissionError(f"H3a: a bare 'defect' for {key} lists no fixes; a final defect is "
                              f"{{'record': 'defect', 'fixes': {list(H3A_LADDER)}}} (the whole ladder)")
    if not isinstance(value, dict):
        raise PermissionError(f"H3a: the record of {key} is {value!r}, not final: its test sets stay closed")
    rec, fixes = value.get("record"), list(value.get("fixes", ()))
    if rec not in ("pass", "defect"):
        raise PermissionError(f"H3a: the record of {key} is {rec!r}, not final: its test sets stay closed")
    if tuple(fixes) != H3A_LADDER[:len(fixes)]:
        raise PermissionError(f"H3a: the fixes of {key} {fixes} are not the ladder {list(H3A_LADDER)} in order")
    if rec == "defect" and len(fixes) < len(H3A_LADDER):       # the ladder is rollout-only: no ceiling stop (R7)
        raise PermissionError(f"H3a: {key} has a defect with fixes {list(H3A_LADDER[len(fixes):])} pending: "
                              f"its test sets stay closed")
    return {"record": rec, "fixes": fixes}


def write_h3a_gate(path, records: dict) -> dict:
    """Write h3a_gate.json from {key: record}; every record must be final (h3a_final), else nothing is written.
    Dict records are written as {"record", "fixes"}; a bare "pass" is kept as is."""
    out = {}
    for k, v in records.items():
        rec = h3a_final(records, k)
        out[k] = v if isinstance(v, str) else rec
    _atomic_json(path, out)
    return out


# ---- contingency (R6 item 14) ------------------------------------------------------------------------------
CONTINGENCY_STEPS = (1, 2, 3, 4)          # PREREG 2, data-cost contingency, in order


DESIGN_NZ = {"A": 2048, "B": 1024}      # the design's fine grids (results/timing_reference.json data_cost_decision)


def study_nz(contingency: dict | None, system: str) -> int:
    """The study's fine grid of `system`: the design's, halved `halvings` times by contingency step 1."""
    h = int((contingency or {}).get("halvings", 0)) if 1 in (contingency or {}).get("steps", []) else 0
    return DESIGN_NZ[system] // 2 ** h


def contingency_record(steps=(), halvings: int | None = None, note: str = "") -> dict:
    """contingency.json (module docstring). halvings: how often step 1 halved N_z (1 or 2; B's 1024 stays >= 256,
    an integer coarsening onto 128 cells), given exactly when step 1 was applied."""
    steps = [int(s) for s in steps]
    # in order: a prefix of the steps, or one from step 2 when step 1 applied zero times (grid convergence failed
    # at N_z/2; PREREG 2)
    if steps not in (list(CONTINGENCY_STEPS[:len(steps)]), list(CONTINGENCY_STEPS[1:1 + len(steps)])):
        raise ValueError(f"contingency steps {steps} are not applied in order (a prefix of {list(CONTINGENCY_STEPS)}, "
                         f"or of {list(CONTINGENCY_STEPS[1:])} when step 1 applied zero times)")
    if (1 in steps) != (halvings is not None):
        raise ValueError("halvings is given exactly when step 1 (N_z halved) was applied")
    if halvings is not None and int(halvings) not in (1, 2):
        raise ValueError(f"halvings = {halvings}: step 1 halves N_z once or twice (B stays >= 256 cells)")
    out = {"steps": steps}
    if halvings is not None:
        out["halvings"] = int(halvings)
    if note:
        out["note"] = str(note)
    return out


def write_contingency(path, steps=(), halvings: int | None = None, note: str = "") -> dict:
    rec = contingency_record(steps, halvings, note)
    _atomic_json(path, rec)
    return rec


# ---- H5's decoder check on the OOD set (R6 item 8) -------------------------------------------------------------
def merge_decoder_gate_ood(paths) -> dict:
    """decoder_gate_ood.json from the per-autoencoder files of cells.decoder_ood_cell: {key: [gate per seed, in seed
    order]} (PREREG 5.1: all seeds of the full-data autoencoders must pass; the analysis applies that). A seed seen
    twice is an error."""
    by = {}
    for p in paths:
        d = _load_json(p)
        seeds = by.setdefault(d["key"], {})
        if int(d["seed"]) in seeds:
            raise ValueError(f"{d['key']} seed {d['seed']} given twice ({p})")
        seeds[int(d["seed"])] = d["gate"]
    return {key: [seeds[s] for s in sorted(seeds)] for key, seeds in by.items()}


def write_decoder_gate_ood(path, paths) -> dict:
    rec = merge_decoder_gate_ood(paths)
    _atomic_json(path, rec)
    return rec


# ---- cost (R6 item 11) -----------------------------------------------------------------------------------------
def merge_cost(paths) -> tuple:
    """(cost.json, cost_latency.json) from the per-arm files of cells.cost_cell (module docstring). An arm seen twice
    for a key is an error."""
    thr, lat = {}, {}
    for p in paths:
        d = _load_json(p)
        k_thr, k_lat = thr.setdefault(d["key"], {}), lat.setdefault(d["key"], {})
        for name, v in d["cost"].items():
            if name in k_thr:
                raise ValueError(f"{d['key']} {name} given twice ({p})")
            k_thr[name], k_lat[name] = float(v["throughput"]), float(v["latency"])
    return thr, lat


def write_cost(path, paths, latency_path=None) -> tuple:
    """Write cost.json at `path` and cost_latency.json beside it (or at latency_path)."""
    thr, lat = merge_cost(paths)
    _atomic_json(path, thr)
    _atomic_json(latency_path or os.path.join(os.path.dirname(os.path.abspath(path)), "cost_latency.json"), lat)
    return thr, lat


# ---- H3a derived from the rows (review M1 (c); R7 and the adversarial read of R7) --------------------------------
H3A_SETS = ("validation", "long_validation")
H3A_VIOLATION_SHARE = 1e-4      # PREREG 6, H3a (R7): entropy and balance violations, per snapshot interval
H3A_CRITERIA = ("defect", "entropy", "balance")
# the arms with the entropy (inequality) correction of Pi (formulation 5.3: port_projection), to which H3a's entropy
# limit applies (author's decision 1): S, S-M and S-L; S-Pi, U+proj and U+F+proj have no correction
ENTROPY_CORRECTED = ("S", "S-M", "S-L")


def expected_projected_cells(key: str, reductions=()) -> dict:
    """{projected arm: seeds} of `key`'s full-data cells (H3a is judged on them only; author's decision 2), from the
    cell list after the reduction steps applied (p3b.train.cells.apply_reductions; a reduced arm is not demanded):
    S, S-M, S-Pi, S-L and the evaluate-also twins U+proj (U's full-data cells) and U+F+proj (U+F's), in
    p3b.ladder.PROJECTED_ARMS order."""
    from p3b.ladder import PROJECTED_ARMS
    from p3b.pilot.rules import pilot_key
    from p3b.train.cells import apply_reductions, cells
    have = {}
    for c in apply_reductions(cells(), list(reductions)):
        if pilot_key(c.system, c.material) == key and c.size == "full":
            for arm in (c.arm,) + tuple(c.evaluate_also):
                if arm in PROJECTED_ARMS:
                    have.setdefault(arm, set()).add(c.seed)
    return {a: sorted(have[a]) for a in PROJECTED_ARMS if a in have}


def expected_projected_arms(key: str, reductions=()) -> tuple:
    """The projected arms with full-data cells for `key` after the reductions (expected_projected_cells)."""
    return tuple(expected_projected_cells(key, reductions))


def _row_counts(p, r) -> dict:
    """{criterion: (intervals counted, intervals)} of one projected row (author's decisions 1 to 3): defect intervals
    (flags.any_defect, an interval counted once if any defect flag of p3b.eval.rollout.DEFECT_FLAGS is set in it) over
    n_intervals, and for a failed rollout ALL its n_intervals; entropy-violation intervals (violations.S) and
    balance-violation intervals (balance_violation_intervals) as recorded, over the row's scored intervals
    (scored_intervals; n_intervals for rows written before it). A failed rollout with no scored interval has no
    counts and contributes 0 of 0 to those two; any other row without counts cannot decide H3a (ValueError)."""
    n = int(r["n_intervals"])
    scored = int(r.get("scored_intervals", n))
    failed = r.get("failed_cycle") is not None
    viol = r.get("violations") or {}
    s, b = viol.get("S"), r.get("balance_violation_intervals")
    if s is None or b is None:
        if not failed:
            raise ValueError(f"{p}: a {r['arm']} {r['set']} row (trajectory {r.get('trajectory')}) without its "
                             f"entropy or balance violation counts: H3a cannot be derived (R7)")
        s, b = s or 0, b or 0
    defect = n if failed else int((r.get("flags") or {}).get("any_defect", 0))
    return {"defect": (defect, n), "entropy": (int(s), scored), "balance": (int(b), scored)}


def derive_h3a(results_dir: str, key: str, defect_bound: float, fixes, reductions=()) -> dict:
    """H3a for `key` (PREREG 6, H3a; R7; author's decisions 1 to 3 on its adversarial read) from every per-cell
    results file under results_dir (any depth; decoder floors excluded): the validation and long-validation rows of
    every expected full-data projected cell (expected_projected_cells after `reductions`), evaluated under `fixes`
    (row["ladder"]["fixes"]). Every expected (arm, seed) must have rows on both sets. Rates are POOLED per arm and
    set: the counted intervals summed over its trajectories and seeds over their summed intervals (_row_counts). The
    key passes when every pooled rate is at most its limit: the defect rate at most `defect_bound` (the key's pilot
    threshold), for every projected arm; the entropy-violation rate at most 1e-4, for the arms with the entropy
    correction (ENTROPY_CORRECTED); the balance-violation rate at most 1e-4, for every projected arm. Returns
    {"record": "pass" | "pending" | "defect", "fixes", "evidence": {"defect_bound", "limits", "rates" {criterion:
    {"<arm> <set>": rate}}, "max_rate", "worst" {criterion: {"arm", "set", "rate", "intervals"} | None}, "failed",
    "n_rows", "cells"}}: "pending" lists `fixes` plus the next fix of the ladder (the projected arms are re-evaluated
    under it with their trained weights), "defect" only after the whole ladder. ValueError when an expected cell has
    no rows under these fixes, or a row lacks its counts."""
    import glob
    from p3b.ladder import check
    from p3b.pilot.rules import pilot_key
    fixes = check(fixes)
    want = expected_projected_cells(key, reductions)
    pooled = {c: {} for c in H3A_CRITERIA}
    seen, n_rows = set(), 0
    for p in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        try:
            doc = _load_json(p)
        except (OSError, ValueError):
            continue
        meta = doc.get("meta") if isinstance(doc, dict) else None
        if not isinstance(meta, dict) or "rows" not in doc or meta.get("kind") == "decoder_floor":
            continue
        if meta.get("system") is None or pilot_key(meta["system"], meta.get("material")) != key:
            continue
        if str(meta.get("size")) != "full":                  # H3a is judged on the full-data cells only
            continue
        for r in doc["rows"]:
            arm = r.get("arm")
            if arm not in want or r.get("set") not in H3A_SETS:
                continue
            if list((r.get("ladder") or {}).get("fixes", [])) != fixes:
                continue
            if r.get("n_intervals") is None:
                raise ValueError(f"{p}: a {arm} row without n_intervals")
            counts = _row_counts(p, r)
            for c in H3A_CRITERIA:
                if c == "entropy" and arm not in ENTROPY_CORRECTED:
                    continue
                k, n = pooled[c].get((arm, r["set"]), (0, 0))
                pooled[c][(arm, r["set"])] = (k + counts[c][0], n + counts[c][1])
            seen.add((arm, int(r["seed"]), r["set"]))
            n_rows += 1
    missing = [f"{a} seed {s} ({set_name})" for a, seeds in want.items() for s in seeds for set_name in H3A_SETS
               if (a, s, set_name) not in seen]
    if missing:
        raise ValueError(f"H3a for {key} under fixes {fixes}: no full-data rows of {', '.join(missing)}")
    limits = {"defect": float(defect_bound), "entropy": H3A_VIOLATION_SHARE, "balance": H3A_VIOLATION_SHARE}
    rates = {c: {} for c in H3A_CRITERIA}
    max_rate = {c: 0.0 for c in H3A_CRITERIA}
    worst = {c: None for c in H3A_CRITERIA}
    for c in H3A_CRITERIA:
        for (arm, set_name), (k, n) in sorted(pooled[c].items()):
            rate = k / n if n else 0.0
            rates[c][f"{arm} {set_name}"] = rate
            if rate > max_rate[c]:
                max_rate[c] = rate
                worst[c] = {"arm": arm, "set": set_name, "rate": rate, "intervals": int(n)}
    failed = [c for c in H3A_CRITERIA if max_rate[c] > limits[c]]
    evidence = {"defect_bound": float(defect_bound), "limits": limits, "rates": rates, "max_rate": max_rate,
                "worst": worst, "failed": failed, "n_rows": n_rows,
                "cells": {a: list(s) for a, s in want.items()}, "reductions": list(reductions)}
    if not failed:
        return {"record": "pass", "fixes": fixes, "evidence": evidence}
    if len(fixes) == len(H3A_LADDER):
        return {"record": "defect", "fixes": fixes, "evidence": evidence}
    return {"record": "pending", "fixes": fixes + [H3A_LADDER[len(fixes)]], "evidence": evidence}


def write_derived_h3a(path, key: str, derived: dict) -> dict:
    """Merge one key's derived record (derive_h3a; "pending" allowed: its fixes are those to re-evaluate under next)
    into h3a_gate.json, the other keys kept."""
    from p3b.ladder import check
    if derived.get("record") not in ("pass", "defect", "pending"):
        raise ValueError(f"not a derived H3a record: {derived!r}")
    check(derived["fixes"])
    if derived["record"] != "pending":
        h3a_final({key: derived}, key)
    old = _load_json(path) if os.path.exists(path) else {}
    old[key] = derived
    _atomic_json(path, old)
    return old
