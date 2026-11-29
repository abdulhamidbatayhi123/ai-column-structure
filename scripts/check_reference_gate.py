"""Apply the reference gates to every trajectory npz in a directory, or write the reference-gate record.

    python scripts/check_reference_gate.py data/reference/A_primary/train
    python scripts/check_reference_gate.py --record results/reference_gate.json data/study

The first form prints one PASS/FAIL line per gate and file (production-ready, integrated and stored closure, rate
identities, fine production, the entropy gate, floor share), an INFO line with the cyclic-steady-state cycle, and
exits non-zero if any gate fails.

The second form (PREREG 6, R6 items 5 and 9) checks every stored trajectory under <root>/<key>/ (all sets,
recursively; key = p3b.pilot.rules.pilot_key, e.g. data/study/A_MOF-303) with the same checks and writes
reference_gate.json:

    {"<key>": "pass" | {"result": "fail", "criterion": "<failed criteria, comma-separated>"}, ...}

(the format p3b/stats/analysis.py reads; p3b.records). A criterion fails when it fails on any trajectory of the key
(a NaN fails), and the criteria are named in the order of `checks`; a key with no stored trajectory fails with
criterion "no stored trajectories". Exit code non-zero if any key failed. The record covers the
per-file criteria of PREREG 5.3 only: the Paper 1 limit at N_z = 2048 and grid convergence are not per-file checks.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from p3b import gates  # noqa: E402

NO_FILES = "no stored trajectories"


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
        ("floor_share", gates.floor_share(f), lambda x: x < gates.FLOOR_SHARE_TOL, f"< {gates.FLOOR_SHARE_TOL:g}"),
    ]
    return [(name, value, bool(value == value and ok(value)), rule) for name, value, ok, rule in spec]   # NaN fails


def record(root: str) -> dict:
    """{key: "pass" | {"result": "fail", "criterion"}} over every stored trajectory of each key directory under root."""
    out = {}
    for d in sorted(p for p in glob.glob(os.path.join(root, "*")) if os.path.isdir(p)):
        files = sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True))
        failed = []
        for f in files:
            for name, _, good, _ in checks(f):
                if not good and name not in failed:
                    failed.append(name)
        order = [c for c in ("production", "closure_integ", "closure_stored", "rate_identity", "fine_production",
                             "entropy_gate", "floor_share") if c in failed]
        if not files:
            order = [NO_FILES]
        out[os.path.basename(d)] = {"result": "fail", "criterion": ", ".join(order)} if order else "pass"
    return out


def write_record(root: str, path: str) -> dict:
    rec = record(root)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1)
    os.replace(tmp, path)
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
