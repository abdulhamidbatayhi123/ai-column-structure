"""T13 (Claude Science, 2026-12-07), part 1 (no torch needed): the r4 and r5 MOF-303 s1 pilot autoencoders differ in
every weight at round-off level (relative 5e-10) although code, data, seed, kit and pinned environment are the same,
while the other seven autoencoder pairs are bit-identical. Kaggle sessions do not all run on the same CPU, and PyTorch
and oneMKL choose their kernels (and MKL its thread count) from the CPU at run time. Autoencoder jobs therefore run with
numerical pins (p3b/numerics.py), set in the kernel before any command loads torch. Each test fails on the code
before the fix (no p3b/numerics.py; no pins in any kernel; pinned and unpinned jobs packed together)."""
import ast
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pins_fix_every_thread_count_the_mkl_branch_and_the_aten_level():
    from p3b import numerics
    v = numerics.pin_vars(1)
    assert v["MKL_CBWR"] == "COMPATIBLE" and v["MKL_DYNAMIC"] == "FALSE" and v["OMP_DYNAMIC"] == "FALSE"
    assert v["ATEN_CPU_CAPABILITY"] == "default"
    assert v["OMP_NUM_THREADS"] == v["MKL_NUM_THREADS"] == v["OPENBLAS_NUM_THREADS"] == "1"
    env = {"ATEN_CPU_CAPABILITY": "avx512", "MKL_NUM_THREADS": "4"}      # what a session may start with
    assert numerics.pin_env(1, env) == v and env == v                    # overridden, not kept


def test_cpu_record_names_the_settings_that_decide_the_kernels():
    from p3b import numerics
    rec = numerics.cpu_record()
    assert set(numerics.RECORD_VARS) <= set(rec["env"]) and rec["logical_cpus"]
    assert "model" in rec


def _spec(pinned):
    job = {"name": "p3b-pilot-ae-x", "system": "pilot", "set": "ae-A_MOF-303-s1", "threads": 1,
           "commands": [["kaggle/pilot_chunk.py", "--piece", "ae-A_MOF-303-s1", "--out", "OUT"]],
           "expect": ["ae_A_MOF-303_pilot_s1.pt"]}
    other = {"name": "p3b-pilot-lr-x", "system": "pilot", "set": "lr-U", "threads": 1,
             "commands": [["kaggle/pilot_chunk.py", "--piece", "lr-U", "--out", "OUT"]], "expect": ["lr_U.json"]}
    if pinned:
        job["pinned"] = True
    return {"kit_slug": "o/p3b-reference-kit", "nz": 0, "jobs": [job, other]}


def _pins_in(script):
    """The dict a kernel script passes to os.environ.update before its commands start ({} if none)."""
    for node in ast.walk(ast.parse(script)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
                and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "environ"):
            assert script.index("os.environ.update(") < script.index("subprocess.Popen(")
            return ast.literal_eval(node.args[0])
    return {}


def test_a_pinned_job_s_kernel_sets_the_pins_before_any_command_and_others_are_unchanged(tmp_path, monkeypatch):
    from p3b import numerics
    rq = _load("run_queue")
    monkeypatch.setattr(rq, "BUILD", str(tmp_path / "build"))
    ks = {k["name"]: k for k in rq.write_kernels(_spec(pinned=True))}
    ae = (tmp_path / "build" / "p3b-pilot-ae-x" / "run.py").read_text()
    lr = (tmp_path / "build" / "p3b-pilot-lr-x" / "run.py").read_text()
    assert _pins_in(ae) == numerics.pin_vars(1)
    assert _pins_in(lr) == {}
    assert lr == rq.RUN_CMDS_PY.format(cmds=_spec(True)["jobs"][1]["commands"], kit_name="p3b-reference-kit",
                                       threads=1, env=None)               # an unpinned kernel is what it was
    assert ks["p3b-pilot-ae-x"]["pinned"] is True and ks["p3b-pilot-lr-x"]["pinned"] is False


def test_a_continuation_session_keeps_the_pins(tmp_path, monkeypatch):
    from p3b import numerics
    rq = _load("run_queue")
    monkeypatch.setattr(rq, "BUILD", str(tmp_path / "build"))
    k = {k["name"]: k for k in rq.write_kernels(_spec(pinned=True))}["p3b-pilot-ae-x"]
    nk = rq.continuation(k, "o/p3b-reference-kit")
    assert _pins_in((pathlib.Path(nk["dir"]) / "run.py").read_text()) == numerics.pin_vars(1)


def test_pinned_and_unpinned_jobs_never_share_a_pack():
    rq = _load("run_queue")
    jobs = ([{"name": f"a{i}", "commands": [["x.py", "OUT"]], "expect": ["a"], "pinned": True} for i in range(3)]
            + [{"name": f"c{i}", "commands": [["x.py", "OUT"]], "expect": ["c"]} for i in range(3)])
    packs = rq.pack_jobs(jobs, 4)
    assert sorted(m["name"] for p in packs for m in p["members"]) == sorted(j["name"] for j in jobs)
    for p in packs:
        kinds = {m["name"][0] for m in p["members"]}
        assert len(kinds) == 1, [m["name"] for m in p["members"]]
        assert bool(p.get("pinned")) == (kinds == {"a"})


def test_without_pinned_jobs_the_packs_are_unchanged():
    rq = _load("run_queue")
    jobs = [{"name": f"c{i}", "commands": [["x.py", "OUT"]], "expect": ["c"]} for i in range(6)]
    packs = rq.pack_jobs(jobs, 4)
    assert [[m["name"] for m in p["members"]] for p in packs] == [["c0", "c1", "c2", "c3"], ["c4", "c5"]]
    assert not any("pinned" in p for p in packs)
