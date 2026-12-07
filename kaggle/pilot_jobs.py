"""The pilot's Kaggle jobs by phase (Plan 5 Task 6; the table in docs/superpowers/plans/
2026-11-09-p3b-pilot-runner.md). Each phase is its own jobs file for kaggle/run_queue.py; the kit is
rebuilt with results/pilot_stage.json between phases (scripts/pilot_collect.py stage N). Kernel
names end in the pilot revision and the first 6 hex digits of the SHA-256 of the stage the phase runs
under (which includes the revision), so a phase rerun after a stage change or a revision (T8 RS-4: R1
changed the autoencoder loss, R3 the pilot data) pushes new kernels instead of reusing finished ones
(plan 5 review I6). Generate a phase's jobs file just before queueing it; none is kept in the repository.
A phase after 0 needs the stage file of the current revision (scripts/pilot_collect.py writes the
revision into it) and refuses any other.

    python kaggle/pilot_jobs.py PHASE OUT.json [results/pilot_stage.json]
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p3b import envcheck  # noqa: E402
from p3b.pilot.pieces import (KEYS, LR_ARMS, PILOT_REVISION, PRIMARY_KEY, TWO_SEEDS, _tag,  # noqa: E402,F401
                              load_stage, restrict, revision_of, stage_sha)

KIT = "abdulhamidbatayhi/p3b-reference-kit"


def _name(piece: str, suffix: str) -> str:
    return "p3b-pilot-" + piece.lower().replace("_", "").replace("+", "p") + "-" + suffix


def _job(piece: str, expect: str, suffix: str, depends_on=None, threads: int = 1, pinned: bool = False) -> dict:
    """One pilot piece per kernel, on one thread (Kaggle, results/timing_arms.json: 4 threads are no faster
    for the arms' small tensors and slower for the structured ones). Autoencoders also run on one thread, and
    `pinned` (p3b/numerics.py: thread counts, MKL's code branch and ATen's kernel level fixed before torch loads):
    every later piece checks their SHA-256, and the r4 and r5 MOF-303 s1 autoencoders, trained on four threads by the
    same code on the same data, differ at round-off level (T13)."""
    name = _name(piece, suffix)
    job = {"name": name, "system": "pilot", "set": piece, "threads": threads,
           "commands": [["kaggle/pilot_chunk.py", "--piece", piece, "--out", "OUT"]], "expect": [expect]}
    if pinned:
        job["pinned"] = True
    if depends_on:
        job["depends_on"] = depends_on
    return job


def data_kernels() -> list:
    """The kernels that generated the current pilot data (kaggle/jobs_pilot_r3.json, named as run_queue names
    them): every pilot kernel mounts their outputs and lays them out itself (pilot_chunk --data-from), so the
    kit carries no data."""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("run_queue", os.path.join(ROOT, "kaggle", "run_queue.py"))
    rq = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(rq)
    kernel_name = rq.kernel_name
    with open(os.path.join(ROOT, "kaggle", "jobs_pilot_r3.json")) as f:
        spec = json.load(f)
    return [kernel_name(j, i) for j in spec["jobs"] for i in range(j["of"])]


def _ae(key: str, seed: int, suffix: str) -> dict:
    sys_, mat = KEYS[key]
    return _job(f"ae-{key}-s{seed}", f"ae_{sys_}_{mat}_pilot_s{seed}.pt", suffix, threads=1, pinned=True)


def phase_jobs(phase: int, stage: dict | None = None, kit_slug: str = KIT) -> dict:
    env = envcheck.env_spec(os.path.join(ROOT, "requirements.txt"))
    # pilot revision, stage and pinned environment (p3b/envcheck.py) in the name: a rerun under any of them is new
    st = restrict(stage or {}, phase)                # phase 0 under the base revision (the h redo keeps it)
    x = f"{revision_of(st)}-{stage_sha(st)[:6]}-e{env['kernel'][-4:]}"
    jobs = []
    if phase == 0:
        jobs += [_job(f"data-{k}", f"data_{k}.json", x) for k in KEYS]
        jobs.append(_job(f"cplk-{PRIMARY_KEY}", f"cplusl_K_{PRIMARY_KEY}.json", x))
    elif phase == 1:
        aes = [_ae(k, 0, x) for k in KEYS] + [_ae(PRIMARY_KEY, s, x) for s in TWO_SEEDS if s != 0]
        primary = _ae(PRIMARY_KEY, 0, x)["name"]
        jobs += aes + [_job(f"lr-{_tag(a)}", f"lr_{_tag(a)}.json", x, None if a == "C+L" else [primary])
                       for a in LR_ARMS]
    elif phase == 2:
        jobs += [_job(f"curve-{_tag(a)}", f"curve_{_tag(a)}.json", x) for a in LR_ARMS]
    elif phase == 3:
        jobs += [_job(f"s-{k}", f"s_{k}.json", x) for k in KEYS] + [_job("wall", "wall_per_iter.json", x)]
    elif phase == 4:
        jobs += [_job(f"two-{a}-s{s}", f"rows_{a}_s{s}.json", x) for a in ("U", "S") for s in TWO_SEEDS]
        jobs += [_job(f"pcq-s{s}", f"rows_Uq_s{s}.json", x) for s in TWO_SEEDS]
    else:
        raise ValueError(f"phase {phase}")
    for j in jobs:          # the sweeps and the S and two-seed runs span sessions (structured arms at the pilot d,
        # C+L; T8 RS-8): run_queue continues them
        j["resumable"] = j["set"].startswith(("lr-", "curve-", "s-", "two-", "pcq-"))
        j["commands"] = [list(c) + ["--data-from", "/kaggle/input"] for c in j["commands"]]
    return {"kit_slug": kit_slug, "nz": 0, "kernel_inputs": data_kernels(), "env": env, "jobs": jobs}


def main(argv) -> None:
    """Write phase argv[0]'s jobs file to argv[1]. Phase 0 reads no stage; a later phase needs the stage
    file (argv[2], default results/pilot_stage.json) of the current pilot revision and refuses any
    other, so no kernel runs under a stale stage (T8 fix review, R1-4)."""
    phase = int(argv[0])
    stage_path = argv[2] if len(argv) > 2 else os.path.join(ROOT, "results", "pilot_stage.json")
    st = load_stage(stage_path, phase, required=True)
    jobs = phase_jobs(phase, st)
    with open(argv[1], "w") as f:
        json.dump(jobs, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
