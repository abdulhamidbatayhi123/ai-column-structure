"""The H6 Kaggle jobs (PREREG Section 6, "H6"; p3b/h6.py; scripts/budget.py prices the same jobs): per
scenario, one search job per H6 arm and seed and one reference job after them.

- Search jobs (kaggle/h6_chunk.py --search ARM SEED SCENARIO): U, U+F and S (A-primary, full data, seeds
  0-4) depend on the cell's training job (its weights) and its autoencoder job; C+L (seeds 0-2) on its
  training job (the multipliers); C at 32 cells is deterministic and untrained, so it depends on nothing.
- Reference job (kaggle/h6_chunk.py --reference SCENARIO): depends on the scenario's 19 search jobs, whose
  outputs it mounts; it writes the scenario record h6_reference_sc<i>.json.
- The eight records are collected into h6_regret.json outside Kaggle, from the downloads
  (kaggle/h6_chunk.py --collect ROOT OUT).

kaggle/run_queue.py tracks producers within one jobs file only, so these jobs belong in the jobs file that
carries the training and autoencoder jobs (kaggle/train_jobs.py evaluation_jobs, built after H3a).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from p3b import h6  # noqa: E402
from p3b.train.cells import LEARNED_WITH_AE, ae_job_name, job_name  # noqa: E402


def h6_jobs(cs, n_scenarios: int = 8) -> list:
    """The H6 job specs (run_queue's {"name", "system", "set", "threads", "commands", "expect", "depends_on"})
    for the H6 cells among cs (p3b.h6.h6_cells: never removed by the reduction order)."""
    hc = h6.h6_cells(cs)
    missing = sorted({(a, s) for a in h6.H6_ARMS for s in range(h6.H6_SEEDS[a])} - {(c.arm, c.seed) for c in hc})
    if missing:
        raise ValueError(f"H6 cells missing from the cell list: {missing} (the five H6 arms are never removed)")
    jobs = []
    for sc in range(n_scenarios):
        names = []
        for c in hc:
            n = h6.search_job_name(c.arm, c.seed, sc)
            deps = [] if c.arm == "C" else [job_name(c)] + ([ae_job_name(c)] if c.arm in LEARNED_WITH_AE else [])
            job = {"name": n, "system": "evaluate", "set": n, "threads": 1,
                   "commands": [["kaggle/h6_chunk.py", "--search", c.arm, str(c.seed), str(sc), "--out", "OUT"]],
                   "expect": [h6.search_file_name(c.arm, c.seed, sc)]}
            if deps:
                job["depends_on"] = deps
            jobs.append(job)
            names.append(n)
        r = h6.reference_job_name(sc)
        jobs.append({"name": r, "system": "evaluate", "set": r, "threads": 1, "depends_on": names,
                     "commands": [["kaggle/h6_chunk.py", "--reference", str(sc), "--out", "OUT"]],
                     "expect": [h6.reference_file_name(sc)]})
    return jobs
