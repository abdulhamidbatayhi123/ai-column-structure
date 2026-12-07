"""T13 (Claude Science, 2026-12-07), part 2 (needs torch): the autoencoder jobs are pinned on one thread, and every
autoencoder records its weights' SHA-256 after the first step and after every epoch, with the CPU and numerical
settings of its run, so two runs that differ can be traced to the epoch and the hardware (the r4 and r5 MOF-303 s1
autoencoders differ at round-off level and nothing recorded either session's CPU). No loss is recorded (blinding).
Each test fails on the code before the fix."""
import importlib.util
import json
import pathlib

import torch

from test_cplusl_resume import ds, pilot_root  # noqa: F401  (fixtures; pilot_root needs ds)

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEY = "A_MOF-303"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pilot_autoencoder_jobs_are_pinned_on_one_thread_and_nothing_else_is():
    pj = _load("pilot_jobs")
    jobs = pj.phase_jobs(1, {})["jobs"]
    aes = [j for j in jobs if j["set"].startswith("ae-")]
    assert len(aes) == 4 and all(j["threads"] == 1 and j.get("pinned") is True for j in aes)
    assert not any(j.get("pinned") for j in jobs if not j["set"].startswith("ae-"))


def test_study_autoencoder_jobs_are_pinned_and_cells_are_not():
    from p3b.train.cells import cells
    jobs = _load("train_jobs").build_jobs(cells())["jobs"]
    aes = [j for j in jobs if j["commands"][0][1] == "--ae"]
    assert aes and all(j.get("pinned") is True and j["threads"] == 1 for j in aes)
    assert not any(j.get("pinned") for j in jobs if j["commands"][0][1] != "--ae")


def test_a_traced_training_computes_exactly_what_an_untraced_one_does():
    from p3b.latent.autoencoder import MLPAutoencoder, train_autoencoder
    from p3b.numerics import params_sha256
    X = torch.randn(300, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    a = MLPAutoencoder(10, 3, width=8)
    torch.manual_seed(0)
    b = MLPAutoencoder(10, 3, width=8)
    trace = []
    train_autoencoder(a, X, epochs=2, seed=0)
    train_autoencoder(b, X, epochs=2, seed=0, trace=trace)
    assert len(trace) == 3 and trace[-1] == params_sha256(b) == params_sha256(a)   # first step + 2 epochs
    assert len(set(trace)) == 3                                                      # the weights move each time


def test_piece_ae_records_the_weight_trace_cpu_and_settings_without_a_loss(pilot_root, tmp_path):  # noqa: F811
    from p3b.pilot import pieces
    out = tmp_path / "ae-job" / "out"
    pt = pieces.piece_ae(pilot_root, KEY, 0, {"d": {KEY: 4}}, out, {"ae_epochs": 2, "ae_width": 8})
    doc = json.loads((out / "ae_A_MOF-303_pilot_s0.json").read_text())
    v = doc["value"]
    assert v["weights"] == {"file": "ae_A_MOF-303_pilot_s0.pt", "sha256": pieces._sha_file(pt)}
    assert len(v["params_sha256_trace"]) == 3
    assert {"env", "logical_cpus", "torch_threads", "aten_cpu_capability"} <= set(v["numerics"])
    assert doc["meta"]["torch"] == torch.__version__ and doc["meta"]["used"]["data"]
    assert "loss" not in json.dumps(doc).lower()


def test_the_same_seed_gives_the_same_trace_twice_in_one_process(pilot_root, tmp_path):  # noqa: F811
    """On one machine and thread count the training is bit-reproducible (the s0 and the other r4/r5 pairs are), so
    a difference between two recorded traces points at the run's CPU or settings, which the record names."""
    from p3b.pilot import pieces
    docs = []
    for i in range(2):
        out = tmp_path / f"o{i}"
        pieces.piece_ae(pilot_root, KEY, 0, {"d": {KEY: 4}}, out, {"ae_epochs": 2, "ae_width": 8})
        docs.append(json.loads((out / "ae_A_MOF-303_pilot_s0.json").read_text())["value"])
    assert docs[0]["params_sha256_trace"] == docs[1]["params_sha256_trace"]
