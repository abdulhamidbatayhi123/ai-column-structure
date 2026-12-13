"""T13 (Claude Science's patch of 2026-12-07; captain ruling B3 of 2026-12-12, option P2). The r4 and r5 MOF-303 s1 pilot
autoencoders differ in every weight at round-off level (relative 5e-10). The Kaggle diagnostic (results/t13_diag, kernels a
to c) showed why: r5's session ran on an AMD EPYC 7B12, r4's on an Intel Xeon (model 79), and the same CPU type reproduces
the weights bit for bit. Pinning MKL's code branch and ATen's kernel level (MKL_CBWR=COMPATIBLE, ATEN_CPU_CAPABILITY=
default) did NOT make the weights CPU-independent and cost about 2.8 times a plain one-thread run, so P2 drops those
pins. Kept: autoencoder jobs on one thread; every run's CPU record (p3b.numerics.cpu_record, which records the MKL and
ATen variables without setting them); the weights' SHA-256 trace; every later piece tied to its autoencoder by hash.

Each test below fails on the T13 patch as applied (aecb360): it set the pins in every autoencoder kernel, marked those
jobs "pinned" and packed them apart."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DROPPED = ("MKL_CBWR", "ATEN_CPU_CAPABILITY", "MKL_DYNAMIC", "OMP_DYNAMIC")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_numerics_sets_nothing_it_only_records():
    from p3b import numerics
    assert not hasattr(numerics, "pin_env") and not hasattr(numerics, "pin_vars") and not hasattr(numerics, "PINS")
    assert set(DROPPED) <= set(numerics.RECORD_VARS)                       # still recorded, as the session has them


def test_cpu_record_names_the_cpu_and_the_settings_that_decide_the_kernels():
    from p3b import numerics
    rec = numerics.cpu_record()
    assert set(numerics.RECORD_VARS) <= set(rec["env"]) and rec["logical_cpus"]
    assert "model" in rec


def _ae_spec():
    """A spec with the pilot's own autoencoder job, as kaggle/pilot_jobs.py builds it from the committed stage."""
    import json
    with open(ROOT / "results" / "pilot_stage.json") as f:
        stage = json.load(f)
    ae = next(j for j in _load("pilot_jobs").phase_jobs(1, stage)["jobs"] if j["set"].startswith("ae-"))
    return {"kit_slug": "o/p3b-reference-kit", "nz": 0, "jobs": [ae]}


def test_an_autoencoder_kernel_is_the_plain_one_thread_kernel(tmp_path, monkeypatch):
    rq = _load("run_queue")
    monkeypatch.setattr(rq, "BUILD", str(tmp_path / "build"))
    spec = _ae_spec()
    job = spec["jobs"][0]
    ks = rq.write_kernels(spec)
    script = (tmp_path / "build" / job["name"] / "run.py").read_text()
    assert script == rq.RUN_CMDS_PY.format(cmds=job["commands"], kit_name="p3b-reference-kit", threads=1, env=None)
    assert not any(v in script for v in DROPPED) and not any("pinned" in k for k in ks)
    nk = rq.continuation(ks[0], "o/p3b-reference-kit")                     # a later session: the same plain kernel
    assert not any(v in (pathlib.Path(nk["dir"]) / "run.py").read_text() for v in DROPPED)


def test_no_pilot_or_study_job_is_marked_pinned_and_autoencoders_run_on_one_thread():
    pj, tj = _load("pilot_jobs"), _load("train_jobs")
    import json
    with open(ROOT / "results" / "pilot_stage.json") as f:
        stage = json.load(f)
    pilot = [j for ph in range(5) for j in pj.phase_jobs(ph, stage)["jobs"]]
    aes = [j for j in pilot if j["set"].startswith("ae-")]
    assert aes and all(j["threads"] == 1 for j in aes)
    assert not any("pinned" in j for j in pilot)
    from p3b.train import cells
    study = tj.build_jobs(cells.cells()[:40])["jobs"]
    assert any("--ae" in c for j in study for c in j.get("commands", [[]])[0])
    assert not any("pinned" in j for j in study)


def test_packs_do_not_separate_jobs_by_a_pinned_mark():
    rq = _load("run_queue")
    jobs = [{"name": f"c{i}", "commands": [["x.py", "OUT"]], "expect": ["c"]} for i in range(6)]
    packs = rq.pack_jobs(jobs, 4)
    assert [[m["name"] for m in p["members"]] for p in packs] == [["c0", "c1", "c2", "c3"], ["c4", "c5"]]
    assert not any("pinned" in p for p in packs)
