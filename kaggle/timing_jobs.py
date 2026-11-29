"""The reference timing re-measured under the current physics (PREREG 10, timing; PREREG 2, data-cost contingency).

results/timing_reference.json came from the Task 10 kernels at ccb5b67 and d222a54 (2026-11-09/10), before
pre-freeze revision R3 changed system A's axial conduction and system B's exchange coefficient. These jobs re-measure
it with the kit's scripts/time_reference.py under the current code:
- system A, MOF-303 and Al-fumarate, at 512, 1024 and 2048 cells: the timing at the design grid (2048) and grid
  convergence at N_z / 2 (1024 against 2048) and at N_z / 4 (512 against 1024), for contingency step 1;
- system B at 256, 512, 1024 and 2048 cells: grid convergence at its design grid against 2 N_z (1024 against 2048)
  and at N_z / 2 and N_z / 4 (512 against 1024, 256 against 512), and its timing;
- each at the centre and at the fast corner of the training box (the largest cell Peclet number), two cycles.

One kernel per (system, material, point), alone in its session on one thread (the registered timing: CPU time on an
idle Kaggle CPU session; PREREG 2), never packed; every kernel installs and records the pinned environment of
requirements.txt (p3b/envcheck.py, PREREG 11). Kernel names carry the physics revision (p3b.provenance.
REFERENCE_PHYSICS) and the environment's tag, so a later revision or a change of pins makes new kernels.

    python kaggle/timing_jobs.py [OUT.json]       # default kaggle/jobs_timing_r3.json
    python kaggle/run_queue.py kaggle/jobs_timing_r3.json
    python scripts/merge_timing.py                # after ALL_OUTPUTS_DOWNLOADED
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p3b import envcheck  # noqa: E402
from p3b.provenance import REFERENCE_PHYSICS  # noqa: E402

KIT = "abdulhamidbatayhi/p3b-reference-kit"
OUT = os.path.join(ROOT, "kaggle", f"jobs_timing_{REFERENCE_PHYSICS.lower()}.json")
# (system, material, grids): N_z = 2048 (A) and 1024 (B) are the design's (p3b.records.DESIGN_NZ)
RUNS = (("A", "MOF-303", (512, 1024, 2048)), ("A", "Al-fumarate", (512, 1024, 2048)), ("B", None, (256, 512, 1024, 2048)))
POINTS = ("centre", "corner")
CYCLES = 2


def out_file(system: str, material: str | None, point: str) -> str:
    return f"timing_{system}_{material}_{point}.json" if material else f"timing_{system}_{point}.json"


def job_name(system: str, material: str | None, point: str, env: dict) -> str:
    key = f"{system}-{material}" if material else system
    return f"p3b-timing-{REFERENCE_PHYSICS}-{key}-{point}-e{env['kernel'][-4:]}".lower().replace("_", "-")


def timing_jobs(kit_slug: str = KIT) -> dict:
    env = envcheck.env_spec(os.path.join(ROOT, "requirements.txt"))
    jobs = []
    for system, material, grids in RUNS:
        for point in POINTS:
            name, f = job_name(system, material, point, env), out_file(system, material, point)
            cmd = ["scripts/time_reference.py", "--system", system] + (["--material", material] if material else [])
            cmd += ["--nz", ",".join(str(n) for n in grids), "--cycles", str(CYCLES), "--threads", "1",
                    "--point", point, "--out", f"OUT/{f}"]
            jobs.append({"name": name, "system": "timing", "set": name, "threads": 1, "alone": True,
                         "commands": [cmd], "expect": [f]})
    return {"kit_slug": kit_slug, "nz": 0, "env": env, "jobs": jobs}


def main(argv) -> None:
    path = argv[0] if argv else OUT
    with open(path, "w") as f:
        json.dump(timing_jobs(), f, indent=1)
    print(path)


if __name__ == "__main__":
    main(sys.argv[1:])
