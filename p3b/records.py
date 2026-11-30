"""The records the confirmatory analysis (p3b/stats/analysis.py) reads beside the per-cell result files (PREREG
Section 6, Analysis specification, pre-freeze revision R6; docs/freeze_decisions_3B.md 1e). Each format is defined
here, with its writer; scripts/records.py writes each from the command line. key: p3b.pilot.rules.pilot_key
("A_MOF-303", "A_Al-fumarate", "B").

h3a_gate.json (R6 item 6; read by kaggle/train_chunk.py --gate, cells.evaluate_cell / floor_cell and the analysis):

    {"<key>": "pass" | {"record": "pass" | "defect" | "pending", "fixes": [<fix>, ...]}, ...}

  fixes: the fixes of the H3a ladder (PREREG 6, H3a; H3A_LADDER) applied to every projected arm, in the ladder's
  order. A record is FINAL, and the key's test sets open, when it is a bare "pass" (no fix) or a dict "pass" or
  "defect"; a dict record must list its fixes as a prefix of the ladder, and a "defect" the whole ladder (R6: a
  defect is final once every fix has been applied; a bare "defect" lists no fixes and is refused, review M2). Anything else (no record, "pending", a defect with a fix still to apply, a fix outside the ladder or
  out of order) keeps the test sets closed. write_h3a_gate (scripts/records.py h3a) writes the dict form.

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

H3A_LADDER = ("halve h", "discrete-gradient integrator", "kappa x 10")      # PREREG 6, H3a, in order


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
    if rec == "defect" and len(fixes) < len(H3A_LADDER) and value.get("stopped") != "ceiling":   # R6 item 29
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


# ---- H3a derived from the flags (review M1 (c)) -----------------------------------------------------------------
H3A_SETS = ("validation", "long_validation")


def expected_projected_arms(key: str) -> tuple:
    """The projected arms with cells for `key` (p3b.train.cells.cells: S, S-M, S-Pi, S-L and the evaluate-also twins
    U+proj, U+F+proj), in p3b.ladder.PROJECTED_ARMS order."""
    from p3b.ladder import PROJECTED_ARMS
    from p3b.pilot.rules import pilot_key
    from p3b.train.cells import cells
    have = set()
    for c in cells():
        if pilot_key(c.system, c.material) == key:
            have.add(c.arm)
            have.update(c.evaluate_also)
    return tuple(a for a in PROJECTED_ARMS if a in have)


H3A_VIOLATION_SHARE = 1e-4      # PREREG 6, H3a (R7): entropy and balance violations, per snapshot interval (the h rule's)
H3A_CRITERIA = ("defect", "entropy", "balance")


def _row_counts(p, r) -> dict:
    """{criterion: intervals} of one projected row (R7): defect intervals (flags.any_defect, an interval counted
    once if any defect flag of p3b.eval.rollout.DEFECT_FLAGS is set in it), entropy-violation intervals
    (violations.S) and balance-violation intervals (balance_violation_intervals). A rollout that failed before
    any interval was scored has no counts and contributes 0 (its failure is capped and reported elsewhere);
    any other row without counts cannot decide H3a (ValueError)."""
    viol = r.get("violations") or {}
    s, b = viol.get("S"), r.get("balance_violation_intervals")
    if s is None or b is None:
        if r.get("failed_cycle") is None:
            raise ValueError(f"{p}: a {r['arm']} {r['set']} row (trajectory {r.get('trajectory')}) without its "
                             f"entropy or balance violation counts: H3a cannot be derived (R7)")
        s, b = s or 0, b or 0
    return {"defect": int((r.get("flags") or {}).get("any_defect", 0)), "entropy": int(s), "balance": int(b)}


def derive_h3a(results_dir: str, key: str, defect_bound: float, fixes, ceiling_ok: bool = True) -> dict:
    """H3a for `key` from every per-cell results file under results_dir (any depth; decoder floors excluded): the
    validation and long-validation rows of each projected arm evaluated under `fixes` (row["ladder"]["fixes"]).
    PREREG 6, H3a (R7): the key passes when every such row stays within three limits, each a share of the row's
    snapshot intervals (n_intervals): projection-defect intervals (flags.any_defect; PREREG 10, an interval counts
    once if any defect flag is set, an unconverged projection or discrete-gradient solve included) at most
    `defect_bound` (the key's pilot threshold); entropy-violation intervals (production below -tau_S,
    violations.S) at most 1e-4; water or energy balance-violation intervals (above 10 x the reference floor,
    balance_violation_intervals; system B by energy alone) at most 1e-4. Returns
    {"record": "pass" | "pending" | "defect", "fixes", "evidence": {"defect_bound", "limits", "max_share", "worst",
    "failed", "n_rows"}}: per criterion its limit, the largest share and the row holding it ({"arm", "set", "seed",
    "trajectory", "share"}, None when no interval is counted), and the criteria failed. "pending" lists `fixes`
    plus the next fix of the ladder (to retrain under), "defect" only after the whole ladder. With ceiling_ok False
    (the next fix's retraining does not fit under the ceiling with every reduction applied; PREREG 11, R6 item
    29), a would-be "pending" is the final {"record": "defect", "fixes", "stopped": "ceiling"}.
    ValueError when a projected arm has no row under these fixes, or a row lacks its counts (_row_counts)."""
    import glob
    from p3b.ladder import check
    from p3b.pilot.rules import pilot_key
    fixes = check(fixes)
    want = expected_projected_arms(key)
    rows, seen = [], set()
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
        for r in doc["rows"]:
            if r.get("arm") in want and r.get("set") in H3A_SETS                     and list((r.get("ladder") or {}).get("fixes", [])) == fixes:
                if r.get("n_intervals") is None:
                    raise ValueError(f"{p}: a {r['arm']} row without n_intervals")
                rows.append((r, _row_counts(p, r)))
                seen.add(r["arm"])
    missing = [a for a in want if a not in seen]
    if missing:
        raise ValueError(f"H3a for {key} under fixes {fixes}: no validation rows of {', '.join(missing)}")
    limits = {"defect": float(defect_bound), "entropy": H3A_VIOLATION_SHARE, "balance": H3A_VIOLATION_SHARE}
    max_share = {c: 0.0 for c in H3A_CRITERIA}
    worst = {c: None for c in H3A_CRITERIA}
    for r, counts in rows:
        n = max(int(r["n_intervals"]), 1)
        for c in H3A_CRITERIA:
            share = counts[c] / n
            if share > max_share[c]:
                max_share[c] = share
                worst[c] = {"arm": r["arm"], "set": r["set"], "seed": int(r["seed"]),
                            "trajectory": int(r["trajectory"]), "share": share}
    failed = [c for c in H3A_CRITERIA if max_share[c] > limits[c]]
    evidence = {"defect_bound": float(defect_bound), "limits": limits, "max_share": max_share, "worst": worst,
                "failed": failed, "n_rows": len(rows)}
    if not failed:
        return {"record": "pass", "fixes": fixes, "evidence": evidence}
    if len(fixes) == len(H3A_LADDER):
        return {"record": "defect", "fixes": fixes, "evidence": evidence}
    if not ceiling_ok:
        return {"record": "defect", "fixes": fixes, "stopped": "ceiling", "evidence": evidence}
    return {"record": "pending", "fixes": fixes + [H3A_LADDER[len(fixes)]], "evidence": evidence}


def write_derived_h3a(path, key: str, derived: dict) -> dict:
    """Merge one key's derived record (derive_h3a; "pending" allowed: its fixes are those to train under next) into
    h3a_gate.json, the other keys kept."""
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
