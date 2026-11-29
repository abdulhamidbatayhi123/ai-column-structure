"""Run one H6 job inside a Kaggle kernel (kaggle/h6_jobs.py; p3b/h6.py), or collect the records locally.

    python kaggle/h6_chunk.py --search S 0 3 --out OUT        # arm, seed, scenario index
    python kaggle/h6_chunk.py --reference 3 --out OUT         # after the scenario's 19 searches
    python kaggle/h6_chunk.py --collect DOWNLOADS results/h6_regret.json

Every evaluator runs the pilot's CSS cycle count for A_MOF-303 (results/pilot_values.json "css"); the pilot
values, d and the decoder come from the kit as for kaggle/train_chunk.py (cell_pilot). Searches find the
trained weights under --weights-from (where the training kernels' outputs are mounted); the reference job
finds the searches under --search-root.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
sys.path.insert(0, ROOT)
if os.path.isdir(os.path.join(ROOT, "paper1")):            # inside the kit
    os.environ.setdefault("P3B_PAPER1_DIR", os.path.join(ROOT, "paper1"))


def n_cycles_from(pilot: dict) -> int:
    from p3b.h6 import KEY
    return int(pilot["css"][KEY])


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--search", nargs=3, metavar=("ARM", "SEED", "SCENARIO"))
    g.add_argument("--reference", type=int, metavar="SCENARIO")
    g.add_argument("--collect", nargs=2, metavar=("ROOT", "OUT_JSON"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--expect", type=int, default=8, help="--collect: the number of scenario records required")
    ap.add_argument("--pilot", default=os.path.join(ROOT, "results", "pilot_values.json"))
    ap.add_argument("--decoder-choice", default=os.path.join(ROOT, "results", "decoder_choice.json"))
    ap.add_argument("--weights-from", default="/kaggle/input")
    ap.add_argument("--search-root", default="/kaggle/input")
    ap.add_argument("--nz", type=int, default=None,
                    help="--reference: the reference grid; default the study's (p3b.records.study_nz of --contingency)")
    ap.add_argument("--contingency", default=os.path.join(ROOT, "results", "contingency.json"))
    ap.add_argument("--gate", default=os.path.join(ROOT, "results", "h3a_gate.json"),
                    help="--search: the H3a fixes per key (p3b.ladder.from_gate): S is the cell retrained under them")
    a = ap.parse_args(argv)
    from p3b import h6
    if a.collect:
        print(h6.collect(a.collect[0], a.collect[1], expect=a.expect), flush=True)
        return
    if not a.out:
        ap.error("--out is required for --search and --reference")
    os.makedirs(a.out, exist_ok=True)
    with open(a.pilot) as f:
        pilot = json.load(f)
    n_cycles = n_cycles_from(pilot)
    if a.reference is not None:
        nz = a.nz
        if nz is None:                    # the study's grid: contingency step 1 halves it (review minor 3)
            from p3b.records import study_nz
            cont = None
            if os.path.exists(a.contingency):
                with open(a.contingency) as f:
                    cont = json.load(f)
            nz = study_nz(cont, "A")
        print(h6.reference_job(a.reference, a.search_root, a.out, n_cycles, N_z=nz), flush=True)
        return
    from kaggle.train_chunk import _with_ladder, cell_pilot, data_dir
    from p3b.train.cells import cells
    arm, seed, sc = a.search[0], int(a.search[1]), int(a.search[2])
    from p3b.ladder import from_gate
    lad = from_gate(a.gate)
    c = next(c for c in h6.h6_cells(cells(lad)) if c.arm == arm and c.seed == seed)
    choice = {}
    if arm in h6.LATENT:
        with open(a.decoder_choice) as f:
            choice = json.load(f)
    print(h6.search_job(arm, seed, sc, a.out, _with_ladder(c, cell_pilot(c, pilot, choice), lad), n_cycles, data_dir(c),
                        a.weights_from), flush=True)


if __name__ == "__main__":
    main()
