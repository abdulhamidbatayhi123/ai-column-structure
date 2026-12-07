"""R8 (freeze_decisions 1f part 2; review of r8-t13, finding 2): an lr_failed arm is reported with each rate's
skipped-iteration count and failed-rollout count and reasons. Counts and reasons only, never a loss (blinding)."""
import math
import types

from p3b.pilot import runs

NAN = float("nan")


def _fake_rollouts(fails):
    def gen(arm, val, n_cycles, h_steps):
        for f in fails:
            yield types.SimpleNamespace(failed_cycle=1 if f else None, error=f or None, X=None)
    return gen


def test_validation_loss_with_a_report_counts_every_failed_rollout(monkeypatch):
    from p3b.eval import rollout as ro
    monkeypatch.setattr(ro, "rollouts", _fake_rollouts(["NonFinite: a", "NonFinite: b", "NonFinite: a"]))
    monkeypatch.setattr(ro, "without_floor", lambda arm: arm)
    rep = {}
    assert math.isnan(runs.validation_loss(object(), None, 2, report=rep))
    assert rep == {"failed_rollouts": 3, "rollouts": 3, "reasons": ["NonFinite: a", "NonFinite: b"]}


def _patch_training(monkeypatch, skipped, fails):
    from p3b.train import trainer
    calls = iter(skipped)

    def train(arm, ds, cfg):
        k = next(calls)
        return {"skipped": k, "skipped_grad": 0, "skip_reasons": {"non-finite state": k} if k else {}}
    monkeypatch.setattr(trainer, "train", train)

    def vloss(arm, val, h_steps, n_cycles=1, report=None):
        if report is not None:
            report.update({"failed_rollouts": fails, "rollouts": 16, "reasons": ["NonFinite: x"] if fails else []})
        return NAN if fails else 1.0
    monkeypatch.setattr(runs, "validation_loss", vloss)


def test_train_curve_records_counts_at_each_checkpoint(monkeypatch, tmp_path):
    _patch_training(monkeypatch, [0, 2], 4)
    failures = []
    curve = runs.train_curve(object(), None, None, 3e-4, 200, 100, 2, 0, failures=failures)
    assert [c[0] for c in curve] == [100, 200]
    assert failures == [
        {"iteration": 100, "skipped": 0, "skipped_grad": 0, "skip_reasons": {}, "failed_rollouts": 4, "rollouts": 16,
         "rollout_reasons": ["NonFinite: x"]},
        {"iteration": 200, "skipped": 2, "skipped_grad": 0, "skip_reasons": {"non-finite state": 2},
         "failed_rollouts": 4, "rollouts": 16, "rollout_reasons": ["NonFinite: x"]}]
    assert "loss" not in str(failures)


def test_a_checkpoint_with_too_many_skipped_records_counts_without_a_rollout(monkeypatch):
    _patch_training(monkeypatch, [60], 0)
    failures = []
    runs.train_curve(object(), None, None, 3e-4, 100, 100, 2, 0, failures=failures)
    assert failures[0]["skipped"] == 60 and failures[0]["failed_rollouts"] is None


def test_the_counts_survive_a_session_resume(monkeypatch):
    _patch_training(monkeypatch, [1], 0)
    monkeypatch.setattr(runs, "_check_checkpoint", lambda ck, it: None)
    earlier = {"iteration": 100, "skipped": 0, "skipped_grad": 0, "skip_reasons": {}, "failed_rollouts": 0,
               "rollouts": 16, "rollout_reasons": []}
    failures = []
    runs.train_curve(object(), None, None, 3e-4, 200, 100, 2, 0, checkpoint="ck.pt",
                     state={"curve": [[100, 1.0]], "it": 100, "failures": [earlier]}, failures=failures)
    assert [f["iteration"] for f in failures] == [100, 200]


def test_the_sweep_keeps_each_rates_counts_across_sessions():
    def one(lr, deadline, inner, failures):
        failures.append({"iteration": 2000, "lr_seen": lr})
        return [(2000, 1.0)]
    fails = {}
    res = runs._sweep((3e-4, 1e-3), one, None, {"done": {"0.0003": 2.0}, "failures": {"0.0003": [{"iteration": 2000}]}},
                      failures=fails)
    assert res == {3e-4: 2.0, 1e-3: 1.0}
    assert fails == {3e-4: [{"iteration": 2000}], 1e-3: [{"iteration": 2000, "lr_seen": 1e-3}]}


# ---- the pieces write the counts beside their results; collect and pilot_rules carry them -----------------
import json

import pytest


@pytest.fixture
def stub(monkeypatch):
    from p3b.pilot import pieces
    written = {}
    monkeypatch.setattr(pieces, "_primary", lambda root: ("ds", "val", {"data": {}}))
    monkeypatch.setattr(pieces, "_session_in", lambda *a, **k: None)
    monkeypatch.setattr(pieces, "_prev_autoencoders", lambda *a, **k: None)
    monkeypatch.setattr(pieces, "_arm_checked", lambda *a, **k: "arm")
    monkeypatch.setattr(pieces, "_write", lambda out, name, value, *a, **k: written.setdefault(name, value))
    return pieces, written


def test_piece_lr_writes_each_rates_counts(stub, monkeypatch, tmp_path):
    pieces, written = stub

    def sweep(*a, failures=None, **k):
        failures.update({3e-4: [{"iteration": 2000, "skipped": 3}], 1e-3: []})
        return {3e-4: NAN, 1e-3: 1.0}
    monkeypatch.setattr(runs, "lr_sweep", sweep)
    pieces.piece_lr("S", "root", {"lr": {}}, str(tmp_path))
    assert written["lr_failures_S.json"] == {"0.0003": [{"iteration": 2000, "skipped": 3}], "0.001": []}


def test_piece_curve_writes_each_checkpoints_counts(stub, monkeypatch, tmp_path):
    pieces, written = stub

    def curve(*a, failures=None, **k):
        failures.append({"iteration": 1000, "failed_rollouts": 2})
        return [(1000, NAN)]
    monkeypatch.setattr(runs, "train_curve", curve)
    pieces.piece_curve("S", "root", {"lr": {"S": 1e-3}}, str(tmp_path))
    assert written["curve_failures_S.json"] == [{"iteration": 1000, "failed_rollouts": 2}]


def test_collect_gathers_the_counts_and_tolerates_missing_files(tmp_path):
    from p3b.pilot import collect
    from p3b.pilot.pieces import LR_ARMS, _tag, _write
    a = [x for x in LR_ARMS if x != "C+L"][0]
    stage = {"d": {}, "lr": {a: 3e-4}}
    _write(tmp_path, f"lr_failures_{_tag(a)}.json", {"0.0003": [{"iteration": 2000}]}, collect.restrict(stage, 1))
    _write(tmp_path, f"curve_failures_{_tag(a)}.json", [{"iteration": 1000}], collect.restrict(stage, 2))
    got = collect.failure_counts(tmp_path, stage)
    assert got[a] == {"lr": {"0.0003": [{"iteration": 2000}]}, "curve": [{"iteration": 1000}]}
    assert all(v == {} for k, v in got.items() if k != a) and "C+L" not in got


def test_pilot_rules_reports_the_lr_failed_arms_counts(tmp_path):
    from test_pilot_script import _inputs, _load, _write
    lr = _inputs(tmp_path)
    _write(tmp_path, "lr_runs.json", {**lr, "S": {"0.0003": NAN, "0.001": NAN, "0.003": NAN}})
    counts = {"S": {"lr": {"0.0003": [{"iteration": 2000, "skipped": 0, "failed_rollouts": 16}]}},
              "U": {"lr": {"0.001": []}}}
    _write(tmp_path, "lr_failures.json", counts)
    v = _load().main(str(tmp_path), str(tmp_path / "pv.json"))
    assert v["lr_failed"] == ["S"] and v["lr_failed_counts"] == {"S": counts["S"]}
    assert "lr_failures.json" in v["inputs_sha256"]


def test_without_the_counts_file_the_lr_failed_counts_are_empty(tmp_path):
    from test_pilot_script import _inputs, _load
    _inputs(tmp_path)
    v = _load().main(str(tmp_path), str(tmp_path / "pv.json"))
    assert v["lr_failed_counts"] == {}
