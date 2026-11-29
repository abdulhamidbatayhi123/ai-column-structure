"""Write the records the confirmatory analysis reads beside the result files (p3b.records; PREREG 6, R6).

    python scripts/records.py contingency --out results/contingency.json [--steps 1 2] [--nz 1024] [--note TEXT]
    python scripts/records.py h3a --out results/h3a_gate.json --key A_MOF-303 --record pass [--fixes "halve h"]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from p3b import records  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("contingency", help="contingency.json (R6 item 14)")
    c.add_argument("--out", required=True)
    c.add_argument("--steps", nargs="*", type=int, default=[])
    c.add_argument("--nz", type=int, default=None)
    c.add_argument("--note", default="")
    h = sub.add_parser("h3a", help="add or replace one key's final record in h3a_gate.json (R6 item 6)")
    h.add_argument("--out", required=True)
    h.add_argument("--key", required=True)
    h.add_argument("--record", required=True, choices=["pass", "defect"])
    h.add_argument("--fixes", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.what == "contingency":
        rec = records.write_contingency(a.out, a.steps, a.nz, a.note)
    else:
        old = {}
        if os.path.exists(a.out):
            with open(a.out) as f:
                old = json.load(f)
        rec = records.write_h3a_gate(a.out, {**old, a.key: {"record": a.record, "fixes_applied": a.fixes}})
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
