"""The reference timing re-measured under the current physics (PREREG 10, timing; PREREG 2, data-cost contingency).

results/timing_reference.json came from kernels at ccb5b67 (2026-11-09), before revision R3 changed system A's axial
conduction and system B's exchange coefficient. The re-measurement:
- scripts/time_reference.py tags every record and grid pair with the reference physics it ran
  (p3b.provenance.REFERENCE_PHYSICS, "R3");
- kaggle/timing_jobs.py writes kaggle/jobs_timing_r3.json for kaggle/run_queue.py: one idle one-thread kernel per
  (system, material, point), the pinned environment, the kit's scripts/time_reference.py;
- scripts/merge_timing.py rebuilds results/timing_reference.json from the downloads, refusing any record without the
  current physics tag, with the commit per record, and recomputes data_cost_decision by the registered rule;
- scripts/check_reference_gate.py refuses a timing file whose physics tag is not the current one (grid_convergence
  fails), so the pre-R3 file can no longer pass the gate.
Offline only: tiny stand-ins, nothing runs on Kaggle."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the physics tag ---------------------------------------------------------------------------------------------
def test_reference_physics_is_r3():
    from p3b.provenance import REFERENCE_PHYSICS
    assert REFERENCE_PHYSICS == "R3"


def test_time_reference_tags_every_record_and_pair_with_the_physics(tmp_path):
    out = tmp_path / "t.json"
    subprocess.run([sys.executable, "scripts/time_reference.py", "--system", "B", "--nz", "32,64", "--cycles", "1",
                    "--threads", "1", "--out", str(out)], cwd=ROOT, check=True, capture_output=True, text=True)
    d = json.loads(out.read_text())
    assert d["physics"] == "R3"
    assert d["records"] and all(r["physics"] == "R3" and r["commit"] for r in d["records"])
    assert d["grid_convergence"] and all(g["physics"] == "R3" and g["commit"] for g in d["grid_convergence"])


# ---- the jobs file -------------------------------------------------------------------------------------------------
def test_timing_jobs_one_idle_one_thread_kernel_per_system_material_and_point():
    tj = _load("kaggle/timing_jobs.py", "timing_jobs")
    spec = tj.timing_jobs()
    assert spec["kit_slug"] == "abdulhamidbatayhi/p3b-reference-kit" and "pack" not in spec
    assert spec["env"]["kernel"].startswith("p3b-env-") and spec["env"]["pins"]["torch"]
    jobs = spec["jobs"]
    assert len(jobs) == 6 and len({j["name"] for j in jobs}) == 6
    seen = set()
    for j in jobs:
        assert j["threads"] == 1 and j["alone"] is True and j["system"] == "timing" and j["set"] == j["name"]
        assert j["name"].startswith("p3b-timing-r3-") and j["name"].endswith("-e" + spec["env"]["kernel"][-4:])
        assert j["name"] == j["name"].lower() and "_" not in j["name"]
        (cmd,) = j["commands"]
        assert cmd[0] == "scripts/time_reference.py"
        a = dict(zip(cmd[1::2], cmd[2::2]))
        assert a["--threads"] == "1" and a["--cycles"] == "2"
        assert a["--out"] == "OUT/" + j["expect"][0]
        nz = [int(x) for x in a["--nz"].split(",")]
        if a["--system"] == "A":
            assert nz == [512, 1024, 2048] and a["--material"] in ("MOF-303", "Al-fumarate")
        else:
            assert nz == [256, 512, 1024, 2048] and "--material" not in a
        seen.add((a["--system"], a.get("--material"), a["--point"]))
    assert seen == {(s, m, p) for s, m in (("A", "MOF-303"), ("A", "Al-fumarate"), ("B", None))
                    for p in ("centre", "corner")}


def test_the_committed_jobs_file_is_the_builders_output():
    tj = _load("kaggle/timing_jobs.py", "timing_jobs")
    assert json.loads((ROOT / "kaggle" / "jobs_timing_r3.json").read_text()) == tj.timing_jobs()


def test_run_queue_writes_one_unpacked_kernel_per_timing_job(tmp_path, monkeypatch):
    import run_queue
    monkeypatch.setattr(run_queue, "BUILD", str(tmp_path / "build"))
    tj = _load("kaggle/timing_jobs.py", "timing_jobs")
    spec = tj.timing_jobs()
    ks = run_queue.write_kernels(spec)
    assert [k["name"] for k in ks] == [j["name"] for j in spec["jobs"]]
    for k in ks:
        assert not k.get("members") and k["threads"] == 1
        run = open(os.path.join(k["dir"], "run.py")).read()
        compile(run, "run.py", "exec")
        assert 'os.environ["OMP_NUM_THREADS"] = "1"' in run and "envcheck.ensure" in run
        meta = json.load(open(os.path.join(k["dir"], "kernel-metadata.json")))
        assert meta["kernel_sources"] == [f"abdulhamidbatayhi/{spec['env']['kernel']}"]
        assert meta["dataset_sources"] == ["abdulhamidbatayhi/p3b-reference-kit"] and meta["enable_internet"] is False


# ---- the merge -----------------------------------------------------------------------------------------------------
def _rec(system, material, nz, cpu, point="centre", physics="R3", ok=True, commit="kit:abc1234"):
    return [{"system": system, "material": material, "N_z": nz, "cycle": c, "cpu_s": cpu, "nfev": 10, "ok": ok,
             "point_name": point, "threads": 1, "commit": commit, **({"physics": physics} if physics else {})}
            for c in (1, 2)]


def _gc(system, material, nc, value, point="centre", physics="R3"):
    return {"system": system, "material": material, "N_coarse": nc, "N_fine": 2 * nc, "value": value,
            "point_name": point, "commit": "kit:abc1234", **({"physics": physics} if physics else {})}


def _outputs(tmp_path, a_cost=None, gc_a=1e-5, gc_b=3e-5, physics="R3"):
    """Stand-in downloads of every job of the jobs file, laid out as run_queue downloads them
    (<root>/<name>/<name>/out/<expected file>). a_cost: {N_z: CPU-s per cycle} for system A."""
    tj = _load("kaggle/timing_jobs.py", "timing_jobs")
    spec = tj.timing_jobs()
    a_cost = a_cost or {512: 3.0, 1024: 9.0, 2048: 25.0}
    root = tmp_path / "timing"
    for j in spec["jobs"]:
        a = dict(zip(j["commands"][0][1::2], j["commands"][0][2::2]))
        s, m, p = a["--system"], a.get("--material"), a["--point"]
        grids = [int(x) for x in a["--nz"].split(",")]
        recs = [r for n in grids for r in _rec(s, m, n, a_cost[n] if s == "A" else 0.001 * n, p, physics)]
        gcv = gc_a if s == "A" else gc_b
        pairs = [_gc(s, m, nc, gcv(nc) if callable(gcv) else gcv, p, physics) for nc in grids[:-1]]
        d = root / j["name"] / j["name"] / "out"
        d.mkdir(parents=True)
        (d / j["expect"][0]).write_text(json.dumps({"records": recs, "grid_convergence": pairs,
                                                    "commit": "kit:abc1234", "physics": physics}))
        (d / "ENV.json").write_text(json.dumps({"kernel": spec["env"]["kernel"], "got": spec["env"]["pins"]}))
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps(spec))
    return root, jobs


def test_merge_rebuilds_the_file_with_the_commit_and_physics_per_record(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path)
    out = tmp_path / "timing_reference.json"
    d = mt.merge(str(jobs), str(root), str(out))
    assert json.loads(out.read_text()) == d
    assert d["physics"] == "R3"
    assert len(d["records"]) == 2 * (2 * 2 * 3 + 2 * 4)      # cycles x (A: 2 materials x 2 points x 3 grids + B)
    assert all(r["physics"] == "R3" and r["commit"] == "kit:abc1234" and r["kernel"].startswith("p3b-timing-r3-")
               for r in d["records"])
    assert all(g["physics"] == "R3" and g["kernel"] for g in d["grid_convergence"])
    assert set(d["kernels"]) == {j["name"] for j in json.loads(jobs.read_text())["jobs"]}
    assert all(k["env"] for k in d["kernels"].values())


def test_merge_refuses_a_record_without_the_current_physics(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path, physics=None)
    with pytest.raises(ValueError, match="physics"):
        mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))
    assert not (tmp_path / "o.json").exists()


def test_merge_refuses_a_missing_output(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path)
    victim = next(root.rglob("timing_B_corner.json"))
    victim.unlink()
    with pytest.raises(FileNotFoundError, match="timing_B_corner.json"):
        mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))


def test_data_cost_not_applied_under_twice_the_budget(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path, a_cost={512: 3.0, 1024: 9.0, 2048: 55.0})     # 1.83 x the 30 s budget
    dc = mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))["data_cost_decision"]
    assert dc["budget_cpu_s_per_cycle"] == 30.0 and dc["threshold"] == 60.0
    assert dc["system_A_2048_exact_max"] == 55.0 and dc["applied"] is False and dc["steps"] == []
    assert (dc["N_z_A"], dc["N_z_B"]) == (2048, 1024)                # the design's grids, never halved here
    assert (dc["study_N_z_A"], dc["study_N_z_B"]) == (2048, 1024) and dc["infeasible"] is False


def test_data_cost_step_1_halves_while_over_budget_and_converged(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path, a_cost={512: 10.0, 1024: 28.0, 2048: 70.0})
    dc = mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))["data_cost_decision"]
    assert dc["applied"] is True and dc["steps"] == [1] and dc["halvings"] == 1
    assert (dc["N_z_A"], dc["N_z_B"]) == (2048, 1024)                # contingency.json carries the halving
    assert (dc["study_N_z_A"], dc["study_N_z_B"]) == (1024, 512)
    assert dc["ratio_after"] == pytest.approx(28.0 / 30.0) and dc["infeasible"] is False
    root2, jobs2 = _outputs(tmp_path / "b", a_cost={512: 10.0, 1024: 40.0, 2048: 70.0})   # 1024 still over: again
    dc2 = mt.merge(str(jobs2), str(root2), str(tmp_path / "o2.json"))["data_cost_decision"]
    assert dc2["steps"] == [1] and dc2["halvings"] == 2 and (dc2["study_N_z_A"], dc2["study_N_z_B"]) == (512, 256)


def test_data_cost_step_1_stops_where_the_grid_does_not_converge(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path, a_cost={512: 10.0, 1024: 35.0, 2048: 70.0},
                          gc_a=lambda nc: 0.05 if nc == 512 else 1e-5)    # 512 against 1024 fails Paper 1's 2 %
    dc = mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))["data_cost_decision"]
    assert dc["halvings"] == 1 and dc["steps"] == [1, 2]              # 35/30 x the step-2 cycle share < 1
    assert dc["ratio_after"] == pytest.approx(35.0 / 30.0 * mt.a_cycles((1, 2)) / mt.a_cycles(()))
    assert mt.a_cycles((1, 2)) == mt.a_cycles((2,)) < mt.a_cycles(())       # step 1 changes the grid, not the cycles


def test_data_cost_infeasible_after_step_4(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path, a_cost={512: 300.0, 1024: 300.0, 2048: 300.0}, gc_a=0.5)
    dc = mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))["data_cost_decision"]
    assert dc["steps"] == [2, 3, 4] and dc["halvings"] is None and dc["infeasible"] is True


def test_merge_refuses_to_price_a_failed_record_at_the_design_grid(tmp_path):
    mt = _load("scripts/merge_timing.py", "merge_timing")
    root, jobs = _outputs(tmp_path)
    f = next(root.rglob("timing_A_MOF-303_corner.json"))
    d = json.loads(f.read_text())
    for r in d["records"]:
        if r["N_z"] == 2048:
            r["ok"], r["cpu_s"] = False, None
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="2048"):
        mt.merge(str(jobs), str(root), str(tmp_path / "o.json"))


def test_merge_grid_tolerance_is_the_gates():
    mt = _load("scripts/merge_timing.py", "merge_timing")
    crg = _load("scripts/check_reference_gate.py", "check_reference_gate")
    assert mt.GRID_TOL == crg.GRID_TOL == 0.02


# ---- the gate refuses a stale timing file --------------------------------------------------------------------------
def _gate_timing(physics="R3", pair_physics="R3"):
    gc = [_gc("A", "MOF-303", 1024, 1e-5, physics=pair_physics), _gc("A", "Al-fumarate", 1024, 1e-5,
                                                                   physics=pair_physics),
          _gc("B", None, 512, 3e-5, physics=pair_physics), _gc("B", None, 1024, 3e-5, physics=pair_physics)]
    return {**({"physics": physics} if physics else {}),
            "data_cost_decision": {"N_z_A": 2048, "N_z_B": 1024}, "grid_convergence": gc}


@pytest.mark.parametrize("physics,pair_physics,ok", [("R3", "R3", True), (None, "R3", False), ("R3", None, False),
                                                     ("R2", "R2", False)])
def test_the_gate_refuses_a_timing_file_of_other_physics(physics, pair_physics, ok):
    crg = _load("scripts/check_reference_gate.py", "check_reference_gate")
    t = _gate_timing(physics, pair_physics)
    assert all(crg._grid_ok(t, k) is ok for k in ("A_MOF-303", "A_Al-fumarate", "B"))


def test_the_committed_pre_r3_timing_file_is_refused():
    """results/timing_reference.json as committed (kernels at ccb5b67 and d222a54, before R3) carries no physics tag:
    grid_convergence fails for every key until the R3 re-measurement is merged."""
    crg = _load("scripts/check_reference_gate.py", "check_reference_gate")
    t = json.loads((ROOT / "results" / "timing_reference.json").read_text())
    if t.get("physics") == "R3":
        pytest.skip("the R3 re-measurement has been merged")
    assert all(not crg._grid_ok(t, k) for k in crg.KEYS)
