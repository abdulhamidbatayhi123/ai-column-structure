"""Captain ruling B3 of 2026-12-12 (T13, P2): the Kaggle CPU type changes speed by roughly 20 to 30 % (results/t13_diag:
the same autoencoder run took 3.3 to 4.0 min on an AMD EPYC 7B12 session and 3.8 to 5.7 min on Intel Xeon sessions), so
every timing and cost-measurement record carries the CPU it ran on (p3b.numerics.cpu_record): arm costs are compared
within one CPU type, and the budget is priced at the slower CPU type observed. Each test fails before the change."""
import importlib.util
import json
import pathlib
import subprocess
import sys

from test_r6_cost import KEY, QUICK, _cp, cstudy, study  # noqa: F401  (fixtures)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _is_cpu_record(rec):
    return isinstance(rec, dict) and "model" in rec and "logical_cpus" in rec and "env" in rec


def test_every_pilot_piece_records_its_cpu(tmp_path):
    from p3b.pilot.pieces import _write
    meta = json.loads(pathlib.Path(_write(tmp_path, "wall_per_iter.json", {"2": {}}, {})).read_text())["meta"]
    assert _is_cpu_record(meta["cpu"])


def test_the_arm_timings_record_their_cpu(tmp_path):
    out = tmp_path / "t.json"
    _script("time_arms").main(["--out", str(out), "--quick"])
    assert _is_cpu_record(json.loads(out.read_text())["cpu"])


def test_the_ceiling_timings_record_their_cpu(tmp_path):
    res = _script("time_ceiling").main(["--quick", "--out", str(tmp_path / "t.json")])
    assert _is_cpu_record(res["cpu"])


def test_every_reference_timing_record_names_its_cpu(tmp_path):
    out = tmp_path / "timing.json"
    subprocess.run([sys.executable, "scripts/time_reference.py", "--system", "B", "--nz", "32", "--cycles", "1",
                    "--threads", "1", "--out", str(out)], capture_output=True, text=True, check=True, cwd=ROOT)
    recs = json.loads(out.read_text())["records"]
    assert recs and all(isinstance(r.get("cpu_model"), str) and r["cpu_model"] for r in recs)


def test_cost_and_training_records_carry_their_cpu(cstudy, tmp_path):  # noqa: F811
    from p3b.train.cells import Cell, cost_cell, train_cell
    c = Cell("U", "A", "MOF-303", "full", 0, ())
    trained = train_cell(c, str(cstudy), str(tmp_path), _cp(), quick=QUICK)
    assert _is_cpu_record(json.loads(pathlib.Path(trained).read_text())["meta"]["cpu"])
    doc = json.loads(cost_cell(c, str(cstudy), str(tmp_path), _cp(), {KEY: "pass"}, quick=QUICK).read_text())
    assert _is_cpu_record(doc["cpu"])
