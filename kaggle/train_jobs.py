"""The study's Kaggle jobs (Plan 4, Task 4): one autoencoder job per (system, material, size, seed)
shared by the learned cells, then one job per cell, depending on its autoencoder job (its outputs
are attached as kernel inputs). Solver cells (C, MUSCL-C, C+L) need no autoencoder.

    python kaggle/train_jobs.py OUT.json          # writes a jobs file for kaggle/run_queue.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p3b import envcheck  # noqa: E402
from p3b.train.cells import (GATED_SETS, LEARNED_WITH_AE, SOLVER_ARMS, VALIDATION_SETS, ae_job_name, cells,  # noqa: E402
                             gate_specs, job_name, learned_with_ae, sensitivity_cells)

KIT = "abdulhamidbatayhi/p3b-reference-kit"
# four one-thread jobs per Kaggle session (PREREG 11; freeze decision 2 (i)): 1.99 x the throughput of one job,
# and one job given four threads is no faster than on one (results/timing_concurrency_batch.json, timing_arms.json)
PACK = 4
# every study kernel runs the pinned environment of requirements.txt (p3b/envcheck.py)
ENV = envcheck.env_spec(os.path.join(ROOT, "requirements.txt"))


def study_cells(choice: dict | None = None) -> list:
    """The study's cells and the registered descriptive sensitivities' (PREREG 6; p3b.train.cells.sensitivity_cells),
    which train and are evaluated like them, each kind and seed on its own autoencoder job."""
    return cells() + sensitivity_cells(choice)


def build_jobs(cs, kit_slug: str = KIT) -> dict:
    from p3b.train.cells import _ae_file
    ae_jobs, jobs = {}, []
    for c in cs:
        if not learned_with_ae(c):
            continue
        n = ae_job_name(c)
        if n not in ae_jobs:
            ae_jobs[n] = {"name": n, "system": "train", "set": n,
                          "commands": [["kaggle/train_chunk.py", "--ae", n, "--out", "OUT"]], "threads": 1,
                          "pinned": True,               # numerical pins (p3b/numerics.py, T13): cells check its hash
                          "expect": [_ae_file(c)]}
    for c in cs:
        n = job_name(c)
        job = {"name": n, "system": "train", "set": n,
               "commands": [["kaggle/train_chunk.py", "--cell", n, "--out", "OUT"]], "expect": [f"{n}.json"],
               "threads": 1, "resumable": True}           # past --hours: RESUME.json, run_queue continues it
        if learned_with_ae(c):
            job["depends_on"] = [ae_job_name(c)]
        jobs.append(job)
    return {"kit_slug": kit_slug, "nz": 0, "pack": PACK, "env": ENV, "jobs": list(ae_jobs.values()) + jobs}


def ladder_jobs(cs, ladder: dict) -> list:
    """Under the H3a ladder (p3b.ladder; R7, rollout-only): the projected arms keep their trained weights and are
    re-evaluated under the key's fixes on the validation sets, for H3a's derivation (judged on full-data cells): one
    job per full-data cell of a projected arm (S, S-M, S-Pi, S-L) or with a projected twin (U: U+proj, U+F: U+F+proj)
    and validation set. Their files are <cell>_<set>_x<n>.json (cells.evaluate_cell); each row carries its ladder."""
    from p3b.ladder import PROJECTED_ARMS
    from p3b.pilot.rules import pilot_key
    jobs = []
    for c in cs:
        fixes = ladder.get(pilot_key(c.system, c.material)) or []
        if not fixes or c.size != "full" or not (c.arm in PROJECTED_ARMS or c.evaluate_also):
            continue
        for set_name in VALIDATION_SETS:
            n = f"{job_name(c)}-v{len(fixes)}{'l' if set_name.startswith('long') else ''}"
            deps = [job_name(c)] + ([ae_job_name(c)] if learned_with_ae(c) else [])
            jobs.append({"name": n, "system": "evaluate", "set": n, "threads": 1, "depends_on": deps,
                         "commands": [["kaggle/train_chunk.py", "--evaluate", job_name(c), set_name, "--out", "OUT"]],
                         "expect": [f"{job_name(c)}_{set_name}_x{len(fixes)}.json"]})
    return jobs


def gate_jobs(cs, kind: str = "mlp", keys=None, kit_slug: str = KIT) -> dict:
    """The full-data decoder gate (PREREG 4, 5.1), run before any cell: one job per gate autoencoder of
    one decoder kind; keys (pilot keys, e.g. "B") restricts it, as the conv wave runs only for keys where
    no MLP d passed (scripts/decoder_choice.py reports them)."""
    from p3b.pilot.rules import pilot_key
    jobs = [{"name": s["name"], "system": "train", "set": s["name"], "threads": 1,
             "commands": [["kaggle/train_chunk.py", "--gate-ae", s["name"], "--out", "OUT"]],
             "expect": [f"gate_{s['name']}.json"]}
            for s in gate_specs(cs, kind) if keys is None or pilot_key(s["system"], s["material"]) in keys]
    return {"kit_slug": kit_slug, "nz": 0, "pack": PACK, "env": ENV, "jobs": jobs}


def evaluation_jobs(cs, sets=GATED_SETS, kit_slug: str = KIT, h6: bool | None = None) -> dict:
    """The second phase, built only after H3a's final record (results/h3a_gate.json in the kit): one job per
    cell and test set, depending on the cell's training job (its weights) and, for latent arms, its
    autoencoder job. The file carries those training and autoencoder jobs too (build_jobs): run_queue
    tracks producers within one jobs file only, and replays the finished ones from their downloads (the
    last continuation of a resumed cell) without pushing them again (T8 fix review).

    H6 (kaggle/h6_jobs.py; R6 item 19) rides in the same file: its searches depend on their training and
    autoencoder jobs, and are not gated on H3a or the decoder gate (the design scenarios are not a test set).
    h6: None adds them when cs holds every H6 cell (the study's cell list), True requires that, False omits them."""
    from p3b.design import SET_SIZES
    from p3b.train.cells import DESIGN_NAME
    jobs = list(build_jobs(cs, kit_slug)["jobs"])
    for c in cs:
        for set_name in sets:
            if (DESIGN_NAME[(c.system, c.material)], set_name) not in SET_SIZES:
                continue                                  # no such set for this system: no empty kernel
            n = f"{job_name(c)}-{set_name.replace('_', '')}"
            deps = [job_name(c)] + ([ae_job_name(c)] if learned_with_ae(c) else [])
            jobs.append({"name": n, "system": "evaluate", "set": n, "threads": 1, "depends_on": deps,
                         "commands": [["kaggle/train_chunk.py", "--evaluate", job_name(c), set_name, "--out", "OUT"]],
                         "expect": [f"{job_name(c)}_{set_name}.json"]})
    # the decoder-only floor (PREREG 6, R1; never removed): one job per A-primary study autoencoder (every size)
    # and test set, after its autoencoder job (scripts/budget.py prices the same jobs)
    floors = {}
    for c in cs:
        if c.arm in LEARNED_WITH_AE and DESIGN_NAME[(c.system, c.material)] == "A_primary":
            floors.setdefault(ae_job_name(c), c)
    for ae, c in floors.items():
        for set_name in sets:
            if (DESIGN_NAME[(c.system, c.material)], set_name) not in SET_SIZES:
                continue
            jobs.append({"name": f"{ae}-floor-{set_name.replace('_', '')}", "system": "evaluate",
                         "set": f"{ae}-floor-{set_name.replace('_', '')}", "threads": 1, "depends_on": [ae],
                         "commands": [["kaggle/train_chunk.py", "--floor", ae, set_name, "--out", "OUT"]],
                         "expect": [f"{ae}_floor_{set_name}.json"]})
    # H5's decoder check (PREREG 5.1 on the OOD set with the study autoencoders; R6 item 8): one job per full-data
    # study autoencoder of a key with an OOD set; p3b.records merges them into decoder_gate_ood.json
    for ae, c in floors.items():
        if c.size == "full" and (DESIGN_NAME[(c.system, c.material)], "ood") in SET_SIZES:
            jobs.append({"name": f"{ae}-decood", "system": "evaluate", "set": f"{ae}-decood", "threads": 1,
                         "depends_on": [ae], "commands": [["kaggle/train_chunk.py", "--decoder-ood", ae, "--out", "OUT"]],
                         "expect": [f"{ae}_decoder_gate_ood.json"]})
    # the cost of every arm (PREREG 5, Cost; R6 item 11): once per system, material and arm, on the full-data seed-0
    # cell's final weights, alone in an idle session on 4 threads (never packed); p3b.records merges cost.json
    for c in cs:
        if "|" in c.arm or c.size != "full" or c.seed != 0 \
                or (DESIGN_NAME[(c.system, c.material)], "long_test") not in SET_SIZES:
            continue
        n = f"{job_name(c)}-cost"
        deps = [job_name(c)] + ([ae_job_name(c)] if c.arm in LEARNED_WITH_AE else [])
        jobs.append({"name": n, "system": "evaluate", "set": n, "threads": 4, "alone": True, "depends_on": deps,
                     "commands": [["kaggle/train_chunk.py", "--cost", job_name(c), "--out", "OUT"]],
                     "expect": [f"{job_name(c)}_cost.json"]})
    from kaggle.h6_jobs import h6_jobs
    from p3b import h6 as _h6
    have = {(c.arm, c.seed) for c in _h6.h6_cells(cs)}
    full = all((a, s) in have for a in _h6.H6_ARMS for s in range(_h6.H6_SEEDS[a]))
    if h6 or (h6 is None and full):
        jobs += h6_jobs(cs)                              # raises if an H6 cell is missing (they are never removed)
    return {"kit_slug": kit_slug, "nz": 0, "pack": PACK, "env": ENV, "jobs": jobs}


if __name__ == "__main__":
    # python kaggle/train_jobs.py OUT.json [h3a_gate.json] [--evaluation]: under the gate's fixes the full-data
    # projected cells get their validation re-evaluations with their trained weights (p3b.ladder, rollout-only);
    # --evaluation writes the second phase (evaluation_jobs, after H3a's final record) instead
    from p3b.ladder import from_gate
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    lad = from_gate(args[1]) if len(args) > 1 else {}
    choice_path = os.path.join(ROOT, "results", "decoder_choice.json")
    choice = json.load(open(choice_path)) if os.path.exists(choice_path) else None
    if "--evaluation" in sys.argv:
        spec = evaluation_jobs(study_cells(choice))        # the sensitivities' test sets beside the design's
    else:
        spec = build_jobs(study_cells(choice))             # the sensitivities train like the design's cells
        spec["jobs"] += ladder_jobs(cells(), lad)
    with open(args[0], "w") as f:
        json.dump(spec, f, indent=1)
