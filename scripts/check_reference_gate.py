"""Apply the reference gates to every trajectory npz in a directory, or write the reference-gate record.

    python scripts/check_reference_gate.py data/reference/A_primary/train
    python scripts/check_reference_gate.py --record results/reference_gate.json data/study

The first form prints one PASS/FAIL line per gate and file (production-ready, integrated and stored closure, rate
identities, fine production, the entropy gate), INFO lines with the share of fine cell-snapshots below the entropy
floor (reported, not a criterion: PREREG 5.3) and the cyclic-steady-state cycle, and exits non-zero if any gate
fails.

The second form (PREREG 6, R6 items 5 and 9) checks every stored trajectory under <root>/<key>/ (all sets,
recursively; key = p3b.pilot.rules.pilot_key, e.g. data/study/A_MOF-303) with the same checks and writes
reference_gate.json:

    {"<key>": "pass" | {"result": "fail", "criterion": "<failed criteria, comma-separated>"}, ...}

(the format p3b/stats/analysis.py reads; p3b.records). A criterion fails when it fails on any trajectory of the key
(a NaN fails), and the criteria are named in the order of `checks`; the floor share is written beside it as
reference_gate_info.json {key: {"floor_share_max", "n_files"}}; a key with no stored trajectory fails with
criterion "no stored trajectories". Exit code non-zero if any key failed.

The two study-level criteria of PREREG 5.3 follow the per-file ones (R6 item 20; `study_level`):
- paper1_limit (system A keys): verify/results_v1_2048.json (verify/v1_large_grid.py): c_w = 0 reproduces Paper 1's
  solver at N = 2048 within the file's own bounds (c, q, T);
- grid_convergence (every key): results/timing_reference.json (scripts/time_reference.py, merge_timing.py): Paper 1's
  grid_convergence criterion (the outlet change relative to its maximum, A also the outlet temperature relative to
  its swing; the record's "value") <= 2 % (Paper 1's gate) on every recorded pair (N_z / 2, N_z) and (N_z, 2 N_z)
  of the key's system and material, with N_z the study's grid (data_cost_decision N_z_A, N_z_B, halved as
  results/contingency.json's step 1 says); no such pair fails. The file and every pair used must carry the current
  reference physics (p3b.provenance.REFERENCE_PHYSICS, "R3", written by time_reference.py and checked again by
  merge_timing.py): a file measured before R3 changed the conduction and exchange physics (the Task 10 kernels at
  ccb5b67 and d222a54 carry no tag) fails grid_convergence until the re-measurement (kaggle/timing_jobs.py) is merged.
A missing file fails its criterion.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from p3b import gates  # noqa: E402
from p3b.provenance import REFERENCE_PHYSICS  # noqa: E402
from p3b.records import study_nz  # noqa: E402

NO_FILES = "no stored trajectories"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TIMING = os.path.join(ROOT, "results", "timing_reference.json")
V1 = os.path.join(ROOT, "verify", "results_v1_2048.json")
CONTINGENCY = os.path.join(ROOT, "results", "contingency.json")
GRID_TOL = 0.02                     # Paper 1's grid-convergence gate (docs/compute_3B.md, Section 3)
PER_FILE = ("production", "closure_integ", "closure_stored", "rate_identity", "fine_production", "entropy_gate")
# floor_share (fine cell-snapshots below the entropy floor) is reported, not a criterion: PREREG 5.3 asks for
# "non-negative fine production on cells above the entropy floor, with the share below it reported" (review M6)
KEYS = ("A_MOF-303", "A_Al-fumarate", "B")


def _read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _paper1_limit_ok(v1) -> bool:
    if not v1 or int(v1.get("N", 0)) != 2048:
        return False
    b = v1["bounds"]
    vals = [(v1["max_rel_diff_c"], b["c"]), (v1["max_rel_diff_q"], b["q"]), (v1["max_abs_diff_T_K"], b["T_K"])]
    return all(x == x and x <= bound for x, bound in vals)


def _grid_ok(timing, key: str, contingency=None) -> bool:
    if not timing or timing.get("physics") != REFERENCE_PHYSICS:      # a file of earlier physics (pre-R3) is refused
        return False
    system, material = (key.split("_", 1) + [None])[:2]
    halved = study_nz(contingency, system) / study_nz(None, system)       # contingency step 1 (review minor 3)
    nz = int(int(timing["data_cost_decision"][f"N_z_{system}"]) * halved)
    pairs = [g for g in timing.get("grid_convergence", ()) if g.get("system") == system
             and g.get("material") == material and (g.get("N_fine"), g.get("N_coarse")) in ((nz, nz // 2), (2 * nz, nz))]
    return bool(pairs) and all(g.get("physics") == REFERENCE_PHYSICS and g.get("value") is not None
                               and g["value"] <= GRID_TOL for g in pairs)


def study_level(keys=KEYS) -> dict:
    """{key: [failed study-level criteria]}: paper1_limit (system A keys) and grid_convergence (module docstring)."""
    timing, v1, cont = _read(TIMING), _read(V1), _read(CONTINGENCY)
    out = {}
    for key in keys:
        failed = []
        if key.startswith("A") and not _paper1_limit_ok(v1):
            failed.append("paper1_limit")
        if not _grid_ok(timing, key, cont):
            failed.append("grid_convergence")
        out[key] = failed
    return out


def checks(f) -> list:
    """[(criterion, value, passed, rule)] of one stored trajectory, in the order printed."""
    meta = gates.load_meta(f)
    ready, why = gates.production_ready(f)
    eg = gates.entropy_gate(f, gates.model_from_meta(meta))
    spec = [
        ("production", 0.0 if ready else 1.0, lambda x: x == 0.0, why or "not a smoke output"),
        ("closure_integ", float(meta["closure_max"]), lambda x: x <= gates.CLOSURE_TOL, f"<= {gates.CLOSURE_TOL:g}"),
        ("closure_stored", gates.stored_closure(f), lambda x: x <= gates.CLOSURE_TOL, f"<= {gates.CLOSURE_TOL:g}"),
        ("rate_identity", gates.rate_identity_max(f), lambda x: x <= 1e-12, "<= 1e-12"),
        ("fine_production", gates.fine_production_min(f), lambda x: x >= -1e-12, ">= -1e-12"),
        ("entropy_gate", eg["min_rate"], lambda x: eg["passed"], f">= -tau_ref = {-eg['tau_ref']:.3e}, {eg['tau_source']}"),
    ]
    return [(name, value, bool(value == value and ok(value)), rule) for name, value, ok, rule in spec]   # NaN fails


def record(root: str) -> dict:
    """{key: "pass" | {"result": "fail", "criterion"}} over every stored trajectory of each key directory under root,
    then the key's study-level criteria."""
    out = {}
    dirs = sorted(p for p in glob.glob(os.path.join(root, "*")) if os.path.isdir(p))
    study = study_level([os.path.basename(d) for d in dirs])
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True))
        failed = []
        for f in files:
            for name, _, good, _ in checks(f):
                if not good and name not in failed:
                    failed.append(name)
        order = [c for c in PER_FILE if c in failed] if files else [NO_FILES]
        order += study[os.path.basename(d)]
        out[os.path.basename(d)] = {"result": "fail", "criterion": ", ".join(order)} if order else "pass"
    return out


def info(root: str) -> dict:
    """{key: {"floor_share_max", "n_files"}}: the largest share of fine cell-snapshots below the entropy floor over
    the key's stored trajectories (reported, never a criterion; None without trajectories)."""
    out = {}
    for d in sorted(p for p in glob.glob(os.path.join(root, "*")) if os.path.isdir(p)):
        files = sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True))
        shares = [float(gates.floor_share(f)) for f in files]
        out[os.path.basename(d)] = {"floor_share_max": max(shares) if shares else None, "n_files": len(files)}
    return out


def _dump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def write_record(root: str, path: str) -> dict:
    """reference_gate.json at `path` and the reported information beside it (reference_gate_info.json)."""
    rec = record(root)
    _dump(rec, path)
    _dump(info(root), os.path.join(os.path.dirname(os.path.abspath(path)), "reference_gate_info.json"))
    return rec


def main(directory: str) -> int:
    files = sorted(glob.glob(os.path.join(directory, "*.npz")))
    if not files:
        print(f"FAIL no npz files in {directory}")
        return 1
    failed = 0
    for f in files:
        name = os.path.basename(f)
        for gate, value, good, rule in checks(f):
            failed += not good
            print(f"{'PASS' if good else 'FAIL'} {gate:15s} {name} {value:.3e} ({rule})")
        print(f"INFO floor_share     {name} {gates.floor_share(f):.3e} (reported, PREREG 5.3)")
        print(f"INFO css_cycle       {name} {gates.css_cycle(f)}")
    return 1 if failed else 0


def cli(argv) -> int:
    if argv and argv[0] == "--record":
        rec = write_record(argv[2], argv[1])
        for key, r in rec.items():
            print(f"PASS {key}" if r == "pass" else f"FAIL {key} {r['criterion']}")
        return 0 if rec and all(r == "pass" for r in rec.values()) else 1
    return main(argv[0])


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
