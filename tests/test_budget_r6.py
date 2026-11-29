"""scripts/budget.py prices the R6 jobs of kaggle/train_jobs.py evaluation_jobs, so the ceiling check at the freeze
includes them: H5's decoder check on the OOD set (one job per full-data A-primary study autoencoder) and the cost
jobs (one per system, material and arm on the full-data seed-0 cell, alone in an idle 4-thread session, never
packed). Assumptions (stated in budget.py): the decoder check is one forward pass of the OOD set, priced at one
training epoch's cost per trajectory-cycle (an upper bound: no backward pass); a learned arm's cost job is a batched
rollout of the long test (48 x 60) per evaluated arm for the throughput plus one batch-1 rollout of a trajectory for
the latency, each at the measured batched step (an upper bound for batch 1; four threads are taken as no faster than
one, results/timing_arms.json); a solver arm's is every grid's long test on 4 worker processes (wall = CPU / 4) plus
one trajectory per grid for the latency."""
import math

import pytest

from test_budget import budget, flat_inputs


def _jobs(t=None):
    return budget.jobs(t or flat_inputs(), budget.design_cells(), iterations=3600, h=1, K=4, n_css=13)


def test_one_decoder_check_per_full_data_a_primary_study_autoencoder():
    t = flat_inputs(ae_epoch=60.0)
    dec = [j for j in _jobs(t) if j["kind"] == "decoder-ood"]
    assert len(dec) == 5 and all(j["stage"] == 3 for j in dec)
    per = 60.0 * (24 * 30) / (256 * 6) / 3600                    # one epoch's cost per trajectory-cycle
    assert all(j["hours"] == pytest.approx(per) and j["blocks"] == {"decoder check on OOD": per} for j in dec)


def test_one_cost_job_per_key_and_arm_alone():
    t = flat_inputs(step=0.1, c=2.0)
    cost = [j for j in _jobs(t) if j["kind"] == "cost"]
    want = {(c["key"], c["arm"]) for c in budget.design_cells() if c["size"] == "full" and c["seed"] == 0
            and c["sens"] is None}
    assert len(cost) == len(want) == 22 and all(j["alone"] and j["stage"] == 3 for j in cost)
    by = {(j["key"], j["arm"]): j for j in cost}
    roll = math.ceil(48 / 48) * 60 * 200 * 0.1 / 3600            # one batched long-test rollout at S's step
    assert by[("B", "S")]["hours"] == pytest.approx(2 * roll)    # throughput + latency rollouts
    assert by[("A_MOF-303", "U")]["hours"] == pytest.approx(2 * 2 * roll)   # U and U+proj
    cpu = 48 * 60 * 4 * 2.0 / 3600                               # C: four grids, 2 CPU-s per cycle
    assert by[("B", "C")]["hours"] == pytest.approx(cpu / 4 + cpu / 48)


def test_cost_jobs_take_a_session_each_and_are_never_packed():
    js = [{"stage": 3, "hours": 1.0}] * 4 + [{"stage": 3, "hours": 0.5, "alone": True}] * 2
    s = budget.packed_sessions(js, slowdown=2.0, startup_s=360.0)
    # one pack of the four one-thread jobs (2 h with the slowdown) and two lone sessions without it
    assert s["kernels"] == 3 and s["sessions"] == 3
    assert s["session_hours"] == pytest.approx(2.0 + 2 * 0.5 + 3 * 0.1)


def test_need_reports_both_blocks():
    n = budget.need(flat_inputs(), 3600, 1, 4, 13)
    assert n["blocks"]["decoder check on OOD"]["hours"] > 0 and n["blocks"]["cost measurement"]["hours"] > 0


# ---- review minor 10 and the ladder's retraining (review M1) -------------------------------------------------
def test_every_alone_job_fits_one_session():
    """cost_cell cannot resume, so a cost job longer than one Kaggle session (11 h of work) is an error."""
    for j in _jobs():
        if j.get("alone"):
            assert j["hours"] <= budget.SESSION_WORK_H
    with pytest.raises(ValueError, match="one Kaggle session"):
        _jobs(flat_inputs(c=2000.0))                         # C's long test far beyond 11 h


def test_ladder_retraining_is_a_contingency_line_not_in_the_total():
    t = flat_inputs(s=1.0, step=0.1)
    n = budget.need(t, 3600, 1, 4, 13)
    lad = n["ladder_contingency"]
    assert set(lad["levels"]) == {1, 2, 3} and lad["total"] == pytest.approx(sum(lad["levels"].values()))
    assert lad["levels"][1] > 0 and lad["levels"][2] > lad["levels"][1]             # the DG step costs more
    assert lad["levels"][3] == pytest.approx(lad["levels"][2])                        # kappa x 10 costs nothing extra
    assert all("ladder" not in b for b in n["blocks"]) and lad["assumptions"]
    cells = [c for c in budget.design_cells() if c["arm"] in ("S", "S-M", "S-Pi", "S-L")]
    # level 1: every retrained cell's training at 2 h (1 s per iteration at every h here) and its validation sets
    train1 = len(cells) * 3600 * 1.0 / 3600
    assert lad["levels"][1] > train1


def test_small_blocks_print_with_enough_digits(capsys, monkeypatch):
    t = flat_inputs()
    t["sources"] = {"train": "x"}
    monkeypatch.setattr(budget, "load_inputs", lambda r: t)
    budget.main(["--iterations", "3600"])
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if "decoder check on OOD" in l)
    assert "0.0 h" not in line and float(line.split()[-2]) > 0
