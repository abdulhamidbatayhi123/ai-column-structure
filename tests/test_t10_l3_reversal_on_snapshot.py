"""T10 L3: system B's flow must reverse ON snapshots (at snapshot ns // 2 of every cycle and at every cycle's first
snapshot). R4's two-end outlet, data._inputs (one input per interval), eval.metrics.release and every balance residual
assume it: an interval's inputs and outflow end hold over the whole interval. A reversal strictly inside an interval
books that interval with the wrong inputs and end, and its energy residual is off by orders of magnitude
(tests/test_t10_r4_constructed_cases.py, last test). The stored direction port cannot show such a reversal, because
the snapshots on both sides of it carry the right direction; the snapshot times do. load_set refuses a B file whose
reversals miss its snapshots. Before the check these files load silently."""
import json

import numpy as np
import pytest

from p3b.generate import generate_trajectory

PT = dict(T_hot=353.15, T_cold=298.15, v=2.0e-3, alpha=0.7, beta=0.8, index=0, n_cycles=2)
NS = 20
HALF = NS // 2
ALIGNED = list(range(0, HALF, 2)) + list(range(HALF, NS, 2))      # every other snapshot: reversal on kept snapshot 5
INSIDE = list(range(0, HALF, 2)) + list(range(HALF + 1, NS, 2))   # the discharge's odd ones: 0.71 into interval 4 -> 5
SHORT = list(range(HALF)) + list(range(HALF, NS, 3))              # 10 charge + 4 discharge: reverses at 10, not at 7


@pytest.fixture(scope="module")
def b_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("t10_l3") / "b.npz"
    assert generate_trajectory("B", PT, None, N_z=32, N_c=8, path=p, n_snap=NS).ok
    return p


def _keep(src, dst, idx):
    """src with only the snapshots idx of every cycle (a file with n_snap = len(idx))."""
    d = np.load(src, allow_pickle=False)
    shape = d["t"].shape
    arr = {k: (d[k][:, idx] if d[k].ndim >= 2 and d[k].shape[:2] == shape else d[k]) for k in d.files}
    meta = json.loads(str(d["meta"]))
    meta["n_snap"] = len(idx)
    arr["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(dst, **arr)
    return dst


def test_files_whose_reversals_fall_on_snapshots_load(b_file, tmp_path):
    from p3b.latent.data import load_set
    for p in (b_file, _keep(b_file, tmp_path / "aligned.npz", ALIGNED)):
        assert load_set([p]).system == "B"


def test_a_reversal_inside_an_interval_is_refused(b_file, tmp_path):
    from p3b.latent.data import load_set
    p = _keep(b_file, tmp_path / "inside.npz", INSIDE)
    assert np.array_equal(np.load(p)["ports_cum"][0, :, 3], [1.0] * 5 + [-1.0] * 5)    # the port looks right
    with pytest.raises(ValueError, match="inside a snapshot interval"):
        load_set([p])


def test_a_direction_that_does_not_reverse_at_mid_cycle_is_refused(b_file, tmp_path):
    from p3b.latent.data import load_set
    with pytest.raises(ValueError, match="does not reverse at snapshot 7"):
        load_set([_keep(b_file, tmp_path / "short.npz", SHORT)])
