"""collect_ae takes only the current revision's autoencoder downloads (kernel names carry -<revision>-<stage6>-):
older revisions' copies of the same file (r4, unrevisioned) are ignored, never compared or copied. The destination
keeps only the collected files."""
import pytest

from p3b.pilot.collect import collect_ae


def _ae(root, kernel, name, content):
    d = root / name.split("_pilot")[0] / kernel / "out"
    d.mkdir(parents=True)
    (d / name).write_bytes(content)


def test_only_the_current_revision_is_collected(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _ae(src, "p3b-pilot-ae-amof-303-s1-r4-1341b8-e1caa", "ae_A_MOF-303_pilot_s1.pt", b"r4")
    _ae(src, "p3b-pilot-ae-amof-303-s1-c21879", "ae_A_MOF-303_pilot_s1.pt", b"old")
    _ae(src, "p3b-pilot-ae-amof-303-s1-r5-9c6cbc-e1caa", "ae_A_MOF-303_pilot_s1.pt", b"r5")
    dst.mkdir()
    (dst / "ae_stale_pilot_s9.pt").write_bytes(b"x")
    out = collect_ae(src, dst, revision="r5")
    assert [p.name for p in out] == ["ae_A_MOF-303_pilot_s1.pt"]
    assert (dst / "ae_A_MOF-303_pilot_s1.pt").read_bytes() == b"r5"
    assert not (dst / "ae_stale_pilot_s9.pt").exists()


def test_two_different_copies_within_the_revision_still_fail(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _ae(src, "p3b-pilot-ae-b-s0-r5-9c6cbc-e1caa", "ae_B_None_pilot_s0.pt", b"a")
    _ae(src, "p3b-pilot-ae-b-s0-r5-777777-e1caa", "ae_B_None_pilot_s0.pt", b"b")
    with pytest.raises(RuntimeError):
        collect_ae(src, dst, revision="r5")
