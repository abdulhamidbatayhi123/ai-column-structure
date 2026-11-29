"""T10 M1 (Claude Science review, 2026-11-25): a kernel that ends in ERROR is collected and flagged, not polled forever.
Each test fails on the code before the fix (the fake CLI raises "the queue did not stop")."""
import importlib.util
import json
import os
import pathlib
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = "p3b-pilot-lr-s-x"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "kaggle" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def rq(tmp_path, monkeypatch):
    m = _load("run_queue")
    monkeypatch.setattr(m, "BUILD", str(tmp_path / "build"))
    monkeypatch.setattr(m, "REG", str(tmp_path / "registry.txt"))
    monkeypatch.setattr(m, "ROOT", str(tmp_path))
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setenv("KAGGLE_CLI", "kaggle")
    return m


def _kaggle_error(rq, monkeypatch, outputs, limit=60):
    """Every pushed kernel ends in ERROR; its output (outputs[name], {relative file: text}) is still downloadable."""
    state, seen = {}, {"pushes": [], "calls": 0}

    def fake_run(cmd, capture_output, text, timeout):
        seen["calls"] += 1
        if seen["calls"] > limit:
            raise RuntimeError("the queue did not stop")
        verb, ref = cmd[2], cmd[3] if len(cmd) > 3 else ""
        if verb == "status":
            s = state.get(ref.split("/")[1])
            out = f'{ref} has status "KernelWorkerStatus.{s}"' if s else "404 Not Found"
        elif verb == "output":
            d = os.path.join(cmd[cmd.index("-p") + 1], "out")
            for f, body in outputs.get(ref.split("/")[1], {}).items():
                p = os.path.join(d, f)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as fh:
                    fh.write(body)
            out = "downloaded"
        else:
            name = os.path.basename(cmd[cmd.index("-p") + 1])
            seen["pushes"].append(name)
            state[name] = "ERROR"
            out = "Kernel version 1 successfully pushed"
        return types.SimpleNamespace(stdout=out, stderr="")
    monkeypatch.setattr(rq.subprocess, "run", fake_run)
    return seen


def _job(name):
    return {"name": name, "system": "pilot", "set": "lr-S", "threads": 1,
            "commands": [["kaggle/pilot_chunk.py", "--piece", "lr-S", "--out", "OUT"]], "expect": ["lr_S.json"]}


def _main(rq, tmp_path, spec):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps(spec))
    rq.main(str(jobs))
    return open(rq.REG).read()


def test_m1_an_errored_kernel_is_flagged_once_and_the_queue_stops(rq, tmp_path, monkeypatch):
    seen = _kaggle_error(rq, monkeypatch, {})
    reg = _main(rq, tmp_path, {"kit_slug": "o/p3b-reference-kit", "nz": 0, "jobs": [_job(BASE)]})
    assert seen["pushes"] == [BASE]
    assert sum(BASE in line and "needs attention" in line for line in reg.splitlines()) == 1
    assert "QUEUE_STOPPED" in reg and "ALL_OUTPUTS_DOWNLOADED" not in reg


def test_m1_a_crashed_member_keeps_the_finished_members_of_its_pack(rq, tmp_path, monkeypatch):
    jobs = [_job("p3b-a"), _job("p3b-b")]
    pack = rq.pack_jobs(jobs, 2)[0]["name"]
    seen = _kaggle_error(rq, monkeypatch, {pack: {"p3b-a/lr_S.json": "{}"}})     # a finished, b crashed
    reg = _main(rq, tmp_path, {"kit_slug": "o/p3b-reference-kit", "nz": 0, "pack": 2, "jobs": jobs})
    assert seen["pushes"] == [pack]
    assert sum("p3b-b" in line and "needs attention" in line for line in reg.splitlines()) == 1
    assert not any("p3b-a " in line and "needs attention" in line for line in reg.splitlines())
    assert "QUEUE_STOPPED" in reg
