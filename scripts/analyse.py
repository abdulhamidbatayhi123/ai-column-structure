"""The confirmatory analysis (PREREG Sections 5 to 8) from a directory of per-cell results.

    python scripts/analyse.py <results dir> <out.json> [--draws 10000]

Reads only files under <results dir> (p3b.stats.analysis documents which; PREREG 6, R6), writes the full result as
JSON to <out.json> and prints, per system and material, the gate outcome, the H1, H2 and H4 words, the
headline row and its sentence, then the Section 7 consistency words and any missing cells.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p3b.stats.analysis import DRAWS, analyse  # noqa: E402


def _summary(res) -> str:
    lines = []
    for key, s in res["systems"].items():
        g = s["gates"]
        words = ", ".join(f"{h} {s['tests'][h]['word']}" for h in ("H1", "H2", "H4") if h in s["tests"])
        lines.append(f"{key}: gates {'FAILED (' + '; '.join(g['outcomes']) + ')' if g['failed'] else 'pass'}"
                     f"; H3a {s['h3a']}" + (f"; {words}" if words else ""))
        hd = s["headline"]
        lines.append(f"  row {hd['row']}{'' if hd.get('registered') else ' (descriptive)'}: {hd['sentence']}")
    for h, v in res["replication"].items():
        lines.append(f"{h}: second isotherm {v['second isotherm']}, system B {v['system B']}")
    if res["missing"]:
        lines.append(f"missing: {len(res['missing'])} entries (see the JSON)")
    for e in res["errors"]:
        lines.append(f"ERROR: {e}")
    lines.append(f"H4 margin {res['h4_margin']} ({res['h4_margin_source']}); {len(res['open'])} choices R6 leaves "
                 "open, listed in the JSON")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args(argv)
    res = analyse(a.results_dir, draws=a.draws)
    tmp = a.out + ".partial"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, a.out)
    print(_summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
