"""Fixes from the T12 adversarial read of R5 (2026-11-29; projects/ai-column-structure/REVIEW_T12_R5.md in the hub).

- C1: the h check could choose h = 1 although S trains only at PILOT_H_STEPS = 2 and R5's own diagnostic shows S
  cannot be trained at h = 1 (18 of 200 iterations skipped, 5 of 16 rollouts failed). The grid is now {2, 4}.
- M2: if the chosen h is not the provisional one, phases 1 to 3 are redone at it (pilot_rules.py stops and says so).
- M4: the wall-clock piece records a failure per (h, arm) instead of losing every value; U-long refuses a missing
  or failed entry at the chosen h.
- M5: autoencoders: a piece is refused if it recorded an autoencoder whose SHA-256 differs from the collected one,
  and a cell refuses several copies of its autoencoder with different contents.
- m12: the dead rules.choose_h (max, the opposite meaning) is removed."""
import json
import os

import pytest
import torch


def test_the_h_grid_is_2_and_4():
    from p3b.pilot import pieces
    assert pieces.H_STEPS_GRID == (2, 4) and pieces.PILOT_H_STEPS in pieces.H_STEPS_GRID


def test_s_h_check_runs_on_the_grid(monkeypatch, tmp_path):
    from p3b.pilot import pieces, runs
    from p3b.train import trainer
    seen = {}
    monkeypatch.setattr(pieces, "files", lambda *a, **k: [])
    monkeypatch.setattr("p3b.latent.data.load_set", lambda paths: "ds")
    monkeypatch.setattr(pieces, "_train_in_sessions", lambda *a, **k: str(tmp_path / "ck.pt"))
    monkeypatch.setattr(pieces, "_prev_autoencoders", lambda *a, **k: None)
    monkeypatch.setattr(pieces, "_arm_checked", lambda *a, **k: "arm")
    monkeypatch.setattr(trainer, "train", lambda arm, ds, cfg: {"skipped": 0})
    monkeypatch.setattr(runs, "too_many_skipped", lambda *a: False)

    class Stop(Exception):
        pass

    def h_check(arm, val, tau, steps):
        seen["steps"] = tuple(steps)
        raise Stop
    monkeypatch.setattr(runs, "h_check", h_check)
    with pytest.raises(Stop):
        pieces.piece_s("B", "root", {"lr": {"S": 1e-3}, "iterations": 10, "tau_S": {"B": 1.0}}, str(tmp_path))
    assert seen["steps"] == (2, 4)


def _wall_setup(monkeypatch, tmp_path, fail):
    from p3b.pilot import pieces, runs
    monkeypatch.setattr(pieces, "files", lambda *a, **k: [])
    monkeypatch.setattr("p3b.latent.data.load_set", lambda paths: "ds")

    def wall(makers, ds, **k):
        (arm,) = makers
        if (k["h_steps"], arm) in fail:
            raise RuntimeError("most timed iterations were skipped")
        return {arm: 2.0 if arm == "S" else 1.0}
    monkeypatch.setattr(runs, "wall_per_iter", wall)
    written = {}
    monkeypatch.setattr(pieces, "_write", lambda out, name, value, *a, **k: written.setdefault("v", value))
    return pieces, written


def test_the_wall_piece_records_a_failure_per_h_and_arm(monkeypatch, tmp_path):
    pieces, written = _wall_setup(monkeypatch, tmp_path, fail={(4, "S-L")})
    pieces.piece_wall("root", {}, str(tmp_path))
    v = written["v"]
    assert set(v) == {"2", "4"}
    assert v["2"]["S"] == 2.0 and v["2"]["U"] == 1.0
    assert v["4"]["S"] == 2.0 and "failed" in v["4"]["S-L"]


def test_u_long_refuses_a_missing_or_failed_entry_at_the_chosen_h():
    from p3b.pilot import rules
    wall = {"2": {"S": 4.0, "U": 1.0}, "4": {"S": {"failed": "x"}, "U": 1.0}}
    assert rules.iterations_ulong_at(1000, wall, 2) == 4000
    with pytest.raises(ValueError):
        rules.iterations_ulong_at(1000, wall, 4)
    with pytest.raises(ValueError):
        rules.iterations_ulong_at(1000, {"2": {"S": 4.0, "U": 1.0}}, 1)


def test_pilot_rules_stops_when_the_chosen_h_is_not_the_provisional_one():
    from p3b.pilot import rules
    assert rules.redo_needed({"A_MOF-303": 2, "A_Al-fumarate": 2, "B": 2}, 2) == []
    assert rules.redo_needed({"A_MOF-303": 4, "A_Al-fumarate": 2, "B": None}, 2) == ["A_MOF-303"]


def test_the_dead_choose_h_is_gone():
    from p3b.pilot import rules
    assert not hasattr(rules, "choose_h")


def _piece(path, used, stage):
    from p3b.pilot.pieces import stage_sha
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": {"stage_sha256": stage_sha(stage), "used": used}, "value": {"x": 1}}, f)


def test_a_piece_that_used_another_autoencoder_is_refused(tmp_path):
    from p3b.pilot.collect import load_piece
    st = {"d": {"B": 16}}
    _piece(str(tmp_path / "k1" / "lr_u.json"), {"autoencoders": {"ae_B_None_pilot_s0.pt": "aaa"}}, st)
    assert load_piece(tmp_path, "lr_u.json", st, ae_hashes={"ae_B_None_pilot_s0.pt": "aaa"}) == {"x": 1}
    with pytest.raises(RuntimeError, match="autoencoder"):
        load_piece(tmp_path, "lr_u.json", st, ae_hashes={"ae_B_None_pilot_s0.pt": "bbb"})


def test_a_cell_refuses_two_different_copies_of_its_autoencoder(tmp_path):
    from p3b.train.cells import Cell, _ae_file, _load_ae
    c = Cell("pilot", "B", None, "full", 0)
    name = _ae_file(c)
    lin = torch.nn.Linear(2, 2)
    for sub, scale in (("a", 1.0), ("b", 2.0)):
        d = tmp_path / sub / "out"
        d.mkdir(parents=True)
        with torch.no_grad():
            lin.weight.fill_(scale)
        torch.save(lin.state_dict(), d / name)
    with pytest.raises(RuntimeError, match="different"):
        _load_ae(c, torch.nn.Linear(2, 2), str(tmp_path / "none"), {"ae_input_root": str(tmp_path)},
                 {"require_ae": True}, None, None)
