"""T10 M2 (Claude Science review, 2026-11-25): reference-chunk kernels run the pinned environment too
(PREREG Section 11: "every pilot and study kernel runs the exact versions pinned"). Fails before the fix: the
reference template had no envcheck and did not mount the wheel kernel."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle"))
ENV = {"kernel": "p3b-env-x", "pins": {"numpy": "2.4.6", "scipy": "1.17.1", "torch": "2.12.0+cpu"}}


@pytest.fixture
def rq(tmp_path, monkeypatch):
    import run_queue
    monkeypatch.setattr(run_queue, "BUILD", str(tmp_path / "build"))
    monkeypatch.setattr(run_queue, "REG", str(tmp_path / "registry.txt"))
    monkeypatch.setattr(run_queue, "ROOT", str(tmp_path))
    d = tmp_path / "data" / "design"
    d.mkdir(parents=True)
    (d / "A_ref.json").write_text(json.dumps({"points": [{"i": i} for i in range(4)]}))
    return run_queue


def _spec(env):
    s = {"kit_slug": "o/p3b-reference-kit", "nz": 8, "jobs": [{"system": "A", "set": "ref", "of": 2}]}
    return {**s, "env": env} if env else s


def test_m2_reference_chunks_check_and_mount_the_pinned_env(rq):
    ks = rq.write_kernels(_spec(ENV))
    assert len(ks) == 2
    for k in ks:
        run = open(os.path.join(k["dir"], "run.py")).read()
        meta = json.load(open(os.path.join(k["dir"], "kernel-metadata.json")))
        assert "envcheck.ensure" in run and "2.12.0+cpu" in run
        assert run.index("envcheck.ensure") < run.index("subprocess.Popen")
        assert "abdulhamidbatayhi/p3b-env-x" in meta["kernel_sources"]
        compile(run, "run.py", "exec")


def test_m2_without_an_env_reference_chunks_are_unchanged_in_behaviour(rq):
    for k in rq.write_kernels(_spec(None)):
        run = open(os.path.join(k["dir"], "run.py")).read()
        assert "ENV = None" in run
        assert json.load(open(os.path.join(k["dir"], "kernel-metadata.json")))["kernel_sources"] == []
        compile(run, "run.py", "exec")
