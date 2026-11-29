"""Write the records the confirmatory analysis reads beside the result files (p3b.records; PREREG 6, R6).

    python scripts/records.py contingency --out results/contingency.json [--steps 1 2] [--halvings 1] [--note TEXT]
    python scripts/records.py h3a --out results/h3a_gate.json --key A_MOF-303 --record pass [--fixes "halve h"]
    python scripts/records.py decoder-ood --out results/decoder_gate_ood.json DOWNLOADS/**/*_decoder_gate_ood.json
    python scripts/records.py cost --out results/cost.json DOWNLOADS/**/*_cost.json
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
    c.add_argument("--halvings", type=int, default=None, help="step 1: N_z halved once (1) or twice (2)")
    c.add_argument("--note", default="")
    h = sub.add_parser("h3a", help="add or replace one key's final record in h3a_gate.json (R6 item 6)")
    h.add_argument("--out", required=True)
    h.add_argument("--key", required=True)
    h.add_argument("--record", required=True, choices=["pass", "defect"])
    h.add_argument("--fixes", nargs="*", default=[])
    for name, what in (("decoder-ood", "decoder_gate_ood.json (R6 item 8)"),
                       ("cost", "cost.json and cost_latency.json beside it (R6 item 11)")):
        m = sub.add_parser(name, help=f"merge the jobs' files into {what}")
        m.add_argument("--out", required=True)
        m.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.what == "contingency":
        rec = records.write_contingency(a.out, a.steps, a.halvings, a.note)
    elif a.what == "decoder-ood":
        rec = records.write_decoder_gate_ood(a.out, a.files)
    elif a.what == "cost":
        rec = records.write_cost(a.out, a.files)
    else:
        old = {}
        if os.path.exists(a.out):
            with open(a.out) as f:
                old = json.load(f)
        rec = records.write_h3a_gate(a.out, {**old, a.key: {"record": a.record, "fixes": a.fixes}})
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
