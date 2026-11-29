"""H6's jobs are queued with the confirmatory evaluation (R6 items 19, 21; PREREG 6, H6): evaluation_jobs carries
kaggle/h6_jobs.py's jobs, in the one jobs file that also carries the training and autoencoder jobs they depend on
(run_queue tracks producers within one file). The design scenarios are not a test set: the H6 jobs are not gated on
H3a or the decoder gate, but every learned search runs after its training (and autoencoder) job."""
import importlib.util
import pathlib
import sys

from p3b.train.cells import LEARNED_WITH_AE, ae_job_name, cells, job_name, sensitivity_cells

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _train_jobs(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("train_jobs", ROOT / "kaggle" / "train_jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evaluation_jobs_carry_the_h6_jobs_and_their_producers(monkeypatch):
    from kaggle.h6_jobs import h6_jobs
    from p3b import h6
    tj = _train_jobs(monkeypatch)
    cs = cells() + sensitivity_cells()
    jobs = tj.evaluation_jobs(cs, kit_slug="o/kit")["jobs"]
    by = {j["name"]: j for j in jobs}
    want = h6_jobs(cs)
    assert len(want) == 8 * 20
    for j in want:
        assert by[j["name"]] == j
    names = set(by)
    assert len(names) == len(jobs)                                     # no duplicate job names
    for j in jobs:                                                     # every producer in the same file
        assert set(j.get("depends_on", ())) <= names, j["name"]
    for c in h6.h6_cells(cs):
        if c.arm == "C":
            continue
        deps = set(by[h6.search_job_name(c.arm, c.seed, 0)]["depends_on"])
        assert job_name(c) in deps and (c.arm not in LEARNED_WITH_AE or ae_job_name(c) in deps)
    for j in want:                                                     # ungated: no H3a or decoder-gate input
        assert not any("--gate" in str(x) for x in j["commands"][0])
