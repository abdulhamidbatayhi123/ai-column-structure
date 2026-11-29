"""The records the confirmatory analysis reads beside the per-cell result files (PREREG Section 6, Analysis
specification, pre-freeze revision R6; docs/freeze_decisions_3B.md 1e). Each format is defined here, with its writer.

h3a_gate.json (R6 item 6; read by kaggle/train_chunk.py --gate and by cells.evaluate_cell / floor_cell):

    {"<key>": {"record": "pass" | "defect" | "pending", "fixes_applied": [<fix>, ...]}, ...}

  key: p3b.pilot.rules.pilot_key ("A_MOF-303", "A_Al-fumarate", "B"). fixes_applied: the fixes of the H3a ladder
  (PREREG 6, H3a) applied to every projected arm, in the ladder's order (a prefix of H3A_LADDER). A record is FINAL,
  and the test sets of that key open, when it is "pass" (after any prefix of the ladder) or "defect" with the whole
  ladder applied (a defect remains after every fix). Anything else (no record, "pending", a defect with a fix still
  to apply, a fix outside the ladder or out of order) keeps the test sets closed. The bare string "pass" is accepted
  as {"record": "pass", "fixes_applied": []}; a bare "defect" is not (it does not list the fixes applied).

contingency.json (R6 item 14): contingency_record. decoder_gate_ood.json (R6 item 8): merge_decoder_gate_ood.
cost.json (R6 item 11): merge_cost. reference_gate.json (R6 item 5): scripts/check_reference_gate.py --record.
scripts/records.py writes each of these from the command line.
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


# ---- H3a ------------------------------------------------------------------------------------------------
def h3a_final(gate: dict, key: str) -> dict:
    """The key's final H3a record {"record", "fixes_applied"}; PermissionError (the test sets stay closed) unless
    the record is final as the module docstring defines."""
    value = gate.get(key)
    if value is None:
        raise PermissionError(f"H3a: no H3a record for {key}: its test sets stay closed")
    if value == "pass":
        value = {"record": "pass", "fixes_applied": []}
    if not isinstance(value, dict):
        if value == "defect":
            raise PermissionError(f"H3a: the defect record of {key} lists no fixes applied: its test sets stay closed")
        raise PermissionError(f"H3a: the record of {key} is {value!r}, not final: its test sets stay closed")
    rec, fixes = value.get("record"), list(value.get("fixes_applied", ()))
    if rec not in ("pass", "defect"):
        raise PermissionError(f"H3a: the record of {key} is {rec!r}, not final: its test sets stay closed")
    if tuple(fixes) != H3A_LADDER[:len(fixes)]:
        raise PermissionError(f"H3a: the fixes of {key} {fixes} are not the ladder {list(H3A_LADDER)} in order")
    if rec == "defect" and len(fixes) < len(H3A_LADDER):
        raise PermissionError(f"H3a: {key} has a defect with fixes {list(H3A_LADDER[len(fixes):])} pending: "
                              f"its test sets stay closed")
    return {"record": rec, "fixes_applied": fixes}


def write_h3a_gate(path, records: dict) -> dict:
    """Write h3a_gate.json from {key: record}; every record must be final (h3a_final), else nothing is written."""
    out = {k: h3a_final(records, k) for k in records}
    _atomic_json(path, out)
    return out


# ---- contingency (R6 item 14) ------------------------------------------------------------------------------
CONTINGENCY_STEPS = (1, 2, 3, 4)          # PREREG 2, data-cost contingency, in order


def contingency_record(steps=(), N_z: int | None = None, note: str = "") -> dict:
    """contingency.json: the data-cost contingency steps applied (PREREG 2; a prefix of 1-4, default none) and the
    values they set, the same for every system and material:

        {"steps_applied": [int, ...], "N_z": int | null, "long_test_cycles": 60 | 40, "h1_cycle": 50 | 30,
         "long_validation_cycles": [40, 60] | [20, 40], "train_pool": 256 | 192, "replication_long_test": 48 | 24,
         "note": str}

    N_z: the fine grid after step 1 (halved once or twice; at least 256, a power of two so that 128 cells divide
    it), null when step 1 was not applied."""
    steps = [int(s) for s in steps]
    if steps != list(CONTINGENCY_STEPS[:len(steps)]):
        raise ValueError(f"contingency steps {steps} are not applied in order (a prefix of {list(CONTINGENCY_STEPS)})")
    if (1 in steps) != (N_z is not None):
        raise ValueError("N_z is given exactly when step 1 (N_z halved) was applied")
    if N_z is not None and (N_z < 256 or N_z & (N_z - 1)):
        raise ValueError(f"N_z = {N_z}: step 1 keeps N_z >= 256 with an integer coarsening onto 128 cells")
    cut = 2 in steps
    return {"steps_applied": steps, "N_z": N_z, "long_test_cycles": 40 if cut else 60, "h1_cycle": 30 if cut else 50,
            "long_validation_cycles": [20, 40] if cut else [40, 60], "train_pool": 192 if 3 in steps else 256,
            "replication_long_test": 24 if 4 in steps else 48, "note": str(note)}


def write_contingency(path, steps=(), N_z: int | None = None, note: str = "") -> dict:
    rec = contingency_record(steps, N_z, note)
    _atomic_json(path, rec)
    return rec


# ---- H5's decoder check on the OOD set (R6 item 8) -------------------------------------------------------------
GATE_STATS = ("field_nrmse", "field_nrmse_channels", "outlet_c", "outlet_T", "balance_N", "balance_E")


def _load_json(p) -> dict:
    with open(p) as f:
        return json.load(f)


def merge_decoder_gate_ood(paths) -> dict:
    """decoder_gate_ood.json from the per-autoencoder files of cells.decoder_ood_cell:

        {"<key>": {<the keys of p3b.latent.autoencoder.decoder_gate / cells.gate_ae's "gate">,
                   "by_seed": {"<seed>": <that seed's gate dict>}}}

    Each statistic is the worst (largest) over the seeds, field_nrmse_per_field per field; passed only if every seed
    passed (PREREG 5.1: all seeds of the full-data autoencoders). A seed seen twice is an error."""
    by = {}
    for p in paths:
        d = _load_json(p)
        seeds = by.setdefault(d["key"], {})
        if str(d["seed"]) in seeds:
            raise ValueError(f"{d['key']} seed {d['seed']} given twice ({p})")
        seeds[str(d["seed"])] = d["gate"]
    out = {}
    for key, seeds in by.items():
        gs = [seeds[s] for s in sorted(seeds, key=int)]
        g = {}
        for n in GATE_STATS:
            vals = [x[n] for x in gs if x.get(n) is not None]
            g[n] = max(vals) if vals else None
        g["field_nrmse_per_field"] = [max(v) for v in zip(*[x["field_nrmse_per_field"] for x in gs])]
        g["passed"] = all(bool(x["passed"]) for x in gs)
        g["by_seed"] = {s: seeds[s] for s in sorted(seeds, key=int)}
        out[key] = g
    return out


def write_decoder_gate_ood(path, paths) -> dict:
    rec = merge_decoder_gate_ood(paths)
    _atomic_json(path, rec)
    return rec


# ---- cost (R6 item 11) -----------------------------------------------------------------------------------------
def merge_cost(paths) -> dict:
    """cost.json from the per-arm files of cells.cost_cell:

        {"<key>": {"<arm, U+proj, U+F+proj, or C@grid / MUSCL-C@grid>": {"throughput": float, "latency": float}}}

    throughput: trajectory-cycles per CPU-second at batch 48 (the solver arms: 48 processes, the summed CPU time);
    latency: CPU-seconds per simulated cycle at batch 1 (PREREG 5, Cost). An arm seen twice for a key is an error."""
    out = {}
    for p in paths:
        d = _load_json(p)
        k = out.setdefault(d["key"], {})
        for name, v in d["cost"].items():
            if name in k:
                raise ValueError(f"{d['key']} {name} given twice ({p})")
            k[name] = {"throughput": float(v["throughput"]), "latency": float(v["latency"])}
    return out


def write_cost(path, paths) -> dict:
    rec = merge_cost(paths)
    _atomic_json(path, rec)
    return rec
