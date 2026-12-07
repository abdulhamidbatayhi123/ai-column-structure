"""R8 (review of r8-t13, finding 3): R8 changes what the phase-1 to phase-3 pieces compute (backtracking Gauss-Newton in
every projection, the learning-rate rule for failed runs, the failure counts, the single-thread autoencoders), so the
rerun is a revision of its own. Its stage hashes and kernel names differ from r5's and r5-h4's, so no output of an
earlier revision is reused or collected. It runs phases 1 to 3 at h = 4, the redo of PREREG 10 (S, S-L and S-Pi
finished no learning-rate run at h = 2 under r5). Phase 0 stays under r5 (author's decision 7), and no further h
redo is asked under it."""
from p3b.pilot import pieces


def test_the_r8_rerun_is_its_own_revision_at_h_4():
    assert pieces.PILOT_REVISION == pieces.REDO_REVISION == "r8-h4"
    assert pieces.PILOT_H_STEPS == pieces.pilot_h_steps() == 4


def test_the_earlier_revisions_keep_their_values():
    assert pieces.PILOT_H_BY_REVISION == {"r5": 2, "r5-h4": 4, "r8-h4": 4}
    assert pieces.BASE_REVISION == {"r5": "r5", "r5-h4": "r5", "r8-h4": "r5"}


def test_phase_0_stays_under_r5_and_later_phases_change_hash():
    assert pieces.revision_of({}) == "r5"
    assert pieces.revision_of({"d": {"A_MOF-303": 24}}) == "r8-h4"


def test_a_later_stage_hash_differs_from_r5_h4s(monkeypatch):
    st = {"d": {"A_MOF-303": 24}, "lr": {"U": 1e-3}}
    now = pieces.stage_sha(st)
    monkeypatch.setattr(pieces, "PILOT_REVISION", "r5-h4")
    assert pieces.stage_sha(st) != now
