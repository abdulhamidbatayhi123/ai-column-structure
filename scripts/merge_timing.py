"""Rebuild results/timing_reference.json from the reference-timing kernels of the current physics.

    python scripts/merge_timing.py [JOBS.json [ROOT [OUT.json]]]

JOBS.json (default kaggle/jobs_timing_r3.json, kaggle/timing_jobs.py) names the kernels and their expected files;
ROOT (default data/reference/timing) is where kaggle/run_queue.py downloaded them (<ROOT>/<kernel>/<kernel>/...).
Every expected file must be there, and every record and grid pair in it must carry the current reference physics
(p3b.provenance.REFERENCE_PHYSICS; written by scripts/time_reference.py): anything else is refused and nothing is
written. Each record and pair keeps the code commit it ran at ("commit", the kit's kit_commit.txt) and gains the
kernel that produced it ("kernel"); "kernels" lists each kernel's commits and the environment from its ENV.json.

data_cost_decision (PREREG 2, data-cost contingency; docs/compute_3B.md §1):
- the budget is 30 CPU-s per system A cycle at the design grid; the contingency applies only if the reference costs
  more than twice that (the largest system A cycle at 2048 cells, both materials, both points, every cycle; B costs
  about a twentieth of A per cycle and has no separate budget);
- once applied, the steps follow in the registered order, each only while the budget is still exceeded, read
  literally (ratio to the budget > 1, CONTINUE_RATIO):
  1. N_z halved for every system (A 2048, B 1024), and halved again (at most twice: B stays >= 256 cells), while Paper
     1's grid-convergence criterion (<= 2 %, the gate's) passes at the new N_z against 2 N_z on every recorded pair of
     every system, material and point, and the new grid's A cost was measured;
  2. long tests and long validation cut from 60 to 40 cycles; 3. train pools cut to 192; 4. the replication
     material's long test cut to 24 trajectories: each scales the cost by the share of confirmatory system A cycles
     left (a_cycles; the cost per cycle is unchanged);
  "infeasible" when the budget is still exceeded after step 4.
- N_z_A and N_z_B stay the design's grids: a halving is recorded in results/contingency.json ("steps", "halvings"
  as here; scripts/records.py contingency), which check_reference_gate.py and p3b.records.study_nz apply on top.
  study_N_z_A and study_N_z_B are the grids that result. system_A_2048_exact_max is the price scripts/budget.py reads.
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p3b.design import SET_SIZES  # noqa: E402
from p3b.provenance import REFERENCE_PHYSICS  # noqa: E402
from p3b.records import DESIGN_NZ  # noqa: E402

JOBS = os.path.join(ROOT, "kaggle", f"jobs_timing_{REFERENCE_PHYSICS.lower()}.json")
DOWNLOADS = os.path.join(ROOT, "data", "reference", "timing")
OUT = os.path.join(ROOT, "results", "timing_reference.json")
BUDGET_A = 30.0                 # CPU-s per system A cycle (docs/compute_3B.md §1)
TRIGGER_RATIO = 2.0             # "exceeds the budget by more than 2x" (PREREG 2)
CONTINUE_RATIO = 1.0            # "each step only while the budget is still exceeded" (PREREG 2), read literally
GRID_TOL = 0.02                 # Paper 1's grid-convergence gate (= scripts/check_reference_gate.py GRID_TOL)
MAX_HALVINGS = 2                # B's 1024 stays >= 256 cells (p3b.records.contingency_record)
A_SYSTEMS = ("A_primary", "A_replication")


def a_cycles(steps=()) -> int:
    """Confirmatory system A trajectory-cycles (pilot sets and the H6 scenarios excluded) after the contingency's
    steps 2 to 4 among `steps`: 2 cuts long tests and long validation to 40 cycles, 3 train pools to 192
    trajectories, 4 the replication material's long test to 24 trajectories."""
    total = 0
    for (system, set_name), (n, cycles) in SET_SIZES.items():
        if system not in A_SYSTEMS or cycles is None or set_name.startswith("pilot"):
            continue
        if 2 in steps and set_name in ("long_test", "long_validation"):
            cycles = 40
        if 3 in steps and set_name == "train":
            n = 192
        if 4 in steps and system == "A_replication" and set_name == "long_test":
            n = 24
        total += n * cycles
    return total


def _a_cost(records, nz: int) -> float | None:
    """The largest system A CPU-s per cycle at nz; None when unmeasured or any record there failed."""
    rs = [r for r in records if r["system"] == "A" and r["N_z"] == nz]
    if not rs or any(not r.get("ok") or r.get("cpu_s") is None for r in rs):
        return None
    return max(float(r["cpu_s"]) for r in rs)


def _converged(grid, nz: dict) -> bool:
    """Paper 1's criterion at every system's grid nz[system] against twice it, on every recorded pair; each system
    and material needs at least one pair."""
    keys = {(g["system"], g.get("material")) for g in grid}
    for system, material in keys:
        pairs = [g for g in grid if g["system"] == system and g.get("material") == material
                 and (g["N_coarse"], g["N_fine"]) == (nz[system], 2 * nz[system])]
        if not pairs or any(g.get("value") is None or not g["value"] <= GRID_TOL for g in pairs):
            return False
    return True


def data_cost_decision(records, grid) -> dict:
    """The registered data-cost rule (module docstring) on the merged records and grid pairs."""
    c0 = _a_cost(records, DESIGN_NZ["A"])
    if c0 is None:
        raise ValueError(f"system A at {DESIGN_NZ['A']} cells: a record failed or is missing, the reference "
                         "cannot be priced")
    a0 = [float(r["cpu_s"]) for r in records if r["system"] == "A" and r["N_z"] == DESIGN_NZ["A"]]
    ratio0 = c0 / BUDGET_A
    steps, h, ratio, notes = [], 0, ratio0, []
    if ratio0 > TRIGGER_RATIO:
        while ratio > CONTINUE_RATIO and h < MAX_HALVINGS:
            nz = {s: n // 2 ** (h + 1) for s, n in DESIGN_NZ.items()}
            c = _a_cost(records, nz["A"])
            if c is None:
                notes.append(f"step 1 stops at {h} halvings: system A at {nz['A']} cells was not measured")
                break
            if not _converged(grid, nz):
                notes.append(f"step 1 stops at {h} halvings: grid convergence fails at {nz} against twice it")
                break
            h, ratio = h + 1, c / BUDGET_A
        if h:
            steps.append(1)
        c_now = ratio * BUDGET_A
        for step in (2, 3, 4):
            if ratio <= CONTINUE_RATIO:
                break
            steps.append(step)
            ratio = c_now / BUDGET_A * a_cycles(steps) / a_cycles(())
    return {"rule": "PREREG 2 data-cost contingency (scripts/merge_timing.py docstring)",
            "budget_cpu_s_per_cycle": BUDGET_A, "threshold": TRIGGER_RATIO * BUDGET_A,
            "trigger_ratio": TRIGGER_RATIO, "continue_ratio": CONTINUE_RATIO,
            "system_A_2048_exact_max": c0, "system_A_2048_exact_mean": sum(a0) / len(a0),
            "ratio_at_design": ratio0, "applied": bool(steps), "steps": steps, "halvings": h or None,
            "ratio_after": ratio, "infeasible": bool(steps) and ratio > CONTINUE_RATIO,
            "N_z_A": DESIGN_NZ["A"], "N_z_B": DESIGN_NZ["B"],
            "study_N_z_A": DESIGN_NZ["A"] // 2 ** h, "study_N_z_B": DESIGN_NZ["B"] // 2 ** h, "notes": notes}


def _find(root: str, kernel: str, name: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, kernel, "**", name), recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"{name} of kernel {kernel}: {len(hits)} files under {os.path.join(root, kernel)}")
    return hits[0]


def merge(jobs_file: str = JOBS, root: str = DOWNLOADS, out_path: str = OUT) -> dict:
    with open(jobs_file) as f:
        spec = json.load(f)
    out = {"source": f"kernels of {os.path.basename(jobs_file)} (kaggle/timing_jobs.py), merged by "
                     "scripts/merge_timing.py", "physics": REFERENCE_PHYSICS, "records": [], "grid_convergence": [],
           "kernels": {}}
    for job in spec["jobs"]:
        kernel = job["name"]
        for name in job["expect"]:
            with open(_find(root, kernel, name)) as f:
                d = json.load(f)
            for kind in ("records", "grid_convergence"):
                for r in d.get(kind, ()):
                    if r.get("physics") != REFERENCE_PHYSICS:
                        raise ValueError(f"{kernel}/{name}: a {kind} entry of physics {r.get('physics')!r}, not "
                                         f"{REFERENCE_PHYSICS!r}: re-measure under the current physics")
                    if kind == "records" and not r.get("commit"):
                        raise ValueError(f"{kernel}/{name}: a record without its code commit")
                    out[kind].append({**r, "kernel": kernel})
        env_files = glob.glob(os.path.join(root, kernel, "**", "ENV.json"), recursive=True)
        env = None
        if env_files:
            with open(env_files[0]) as f:
                e = json.load(f)
            env = {"kernel": e.get("kernel"), "got": e.get("got"), "python": e.get("python")}
        out["kernels"][kernel] = {"commits": sorted({r["commit"] for r in out["records"] if r["kernel"] == kernel}),
                                  "env": env}
    out["data_cost_decision"] = data_cost_decision(out["records"], out["grid_convergence"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".partial"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, out_path)
    return out


def main(argv) -> None:
    out = merge(*argv[:3])
    dc = out["data_cost_decision"]
    print(len(out["records"]), "records,", len(out["grid_convergence"]), "grid-convergence pairs, physics",
          out["physics"], "->", argv[2] if len(argv) > 2 else OUT)
    print(f"data cost: largest system A cycle at {dc['N_z_A']} cells {dc['system_A_2048_exact_max']:.1f} CPU-s "
          f"({dc['ratio_at_design']:.2f} x the budget); steps {dc['steps']}, halvings {dc['halvings']}, "
          f"study grids A {dc['study_N_z_A']} B {dc['study_N_z_B']}, infeasible {dc['infeasible']}")


if __name__ == "__main__":
    main(sys.argv[1:])
