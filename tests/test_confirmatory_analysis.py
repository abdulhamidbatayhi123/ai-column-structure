"""The confirmatory analysis end to end (PREREG Sections 5 to 8; p3b.stats.analysis, scripts/analyse.py).

Synthetic per-cell results only, written in the format p3b.train.cells writes (train_cell: <job>.json with
the validation rows; evaluate_cell and the solver cells: <job>_<set>.json; floor_cell:
<ae job>_floor_<set>.json; rows as p3b.eval.evaluate.evaluate and evaluate_files return them, tagged with
arm, set and design_index). No pilot or study output is read. Each world must land on the decision-list
row the PREREG gives for it:
  (a1) a precise null (no arm differs, little noise): H1, H2 REFUTED, H4 EQUIVALENT, H3a pass -> row 8a;
  (a2) a noisy null: every word INCONCLUSIVE -> row 14, printed with the rules' power;
  (b)  S beats every other arm by a factor 2 in all three systems -> row 2 with the attribution labels,
       CONSISTENT replication words and "useful against the coarse solver";
  (c)  A-primary decisive, the replication isotherm a precise null -> row 2, demoted to "helps in one
       setting" because the second isotherm is INCONSISTENT (PREREG 8, qualifier 2);
  (d)  gate failures: S fails the competence gate (row 1, "structure prevents a competent fit"); no
       decoder passes for system B (row 1, "not testable");
  (e)  a missing cell (S, size 32, one seed) makes H2 NOT TESTABLE, and one failed S seed (capped at 0.5
       from cycle 30, PREREG 5) makes H1 REFUTED (its interval reaches 1, so not REVERSED) -> row 14.
Plus: the analysis opens nothing outside the results directory it is given.
"""
from __future__ import annotations

import json
import math
import os
import sys
import zlib

import numpy as np
import pytest

from p3b.pilot.rules import pilot_key
from p3b.train.cells import ae_job_name, cells, job_name

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEYS = ("A_MOF-303", "A_Al-fumarate", "B")
N_TRAJ = {"long_test": 48, "ood": 24, "validation": 32}
N_CYC = {"long_test": 60, "ood": 30, "validation": 6}
SIZES = ("full", 32)                 # the learning-curve sizes 16/64/128 are descriptive and not analysed
DRAWS = 150                          # bootstrap draws in the tests (the registered 10,000 is the CLI default; one
                                     # HL takes about 1.4 ms here, so 10,000 draws per interval is minutes per world)
GRIDS = {"C": (16, 32, 64, 128), "MUSCL-C": (32, 64)}


def _row_arms(c):
    if c.arm in GRIDS:
        return [f"{c.arm}@{g}" for g in GRIDS[c.arm]]
    return [c.arm, *c.evaluate_also]


def _dump(path, meta, rows):
    with open(path, "w") as f:
        json.dump({"meta": dict(meta, commit="synthetic"), "rows": rows}, f)


def make_world(root, factors=None, sigma=0.02, sigma_seed=0.0, seed=0, competence=None, drop=(), fail=None,
               decoder=None, h3a="pass", cost=None, power=True, margin=1.10):
    """Write a synthetic results directory. factors {key: {row arm: f}} multiplies every error of that
    arm (default 1); log error = log base_t + log f + sigma_seed * b[seed, arm] + sigma * z[t, seed, arm],
    capped at 0.5. competence {key: {arm: e}} sets that arm's validation e. drop: {(key, arm, size, seed)}
    cells never written. fail: {(key, arm, size, seed): cycle} capped at 0.5 from that cycle on (long test)."""
    os.makedirs(root, exist_ok=True)
    factors = factors or {}
    competence = competence or {}
    fail = fail or {}
    for c in cells():
        if c.size not in SIZES:
            continue
        key = pilot_key(c.system, c.material)
        if (key, c.arm, c.size, c.seed) in drop:
            continue
        sets = ["long_test"] + (["ood"] if key == "A_MOF-303" and c.size == "full" else [])
        meta = {"arm": c.arm, "system": c.system, "material": c.material, "size": c.size, "seed": c.seed}
        for set_name in sets + ["validation"]:
            n_t, n_c = N_TRAJ[set_name], N_CYC[set_name]
            rows = []
            for arm in _row_arms(c):
                rng_t = np.random.default_rng([seed, KEYS.index(key), n_t])
                base = np.exp(0.3 * rng_t.standard_normal(n_t))
                rng = np.random.default_rng([seed, KEYS.index(key), n_t, zlib.crc32(arm.encode()), c.seed,
                                             0 if c.size == "full" else 1])
                b = sigma_seed * rng.standard_normal()
                z = sigma * rng.standard_normal(n_t)
                f = factors.get(key, {}).get(arm, 1.0)
                for t in range(n_t):
                    eps = min(0.5, 0.02 * base[t] * f * math.exp(b + z[t]))
                    e = min(0.5, 0.01 * base[t] * f * math.exp(b + z[t]))
                    if set_name == "validation" and arm in competence.get(key, {}):
                        e = competence[key][arm]
                    e_l, eps_l, failed = [e] * n_c, [eps] * n_c, None
                    k = fail.get((key, arm, c.size, c.seed)) if set_name == "long_test" else None
                    if k is not None:
                        failed = k
                        e_l = e_l[:k - 1] + [0.5] * (n_c - k + 1)
                        eps_l = eps_l[:k - 1] + [0.5] * (n_c - k + 1)
                    rows.append({"arm": arm, "trajectory": t, "seed": c.seed, "set": set_name, "design_index": t,
                                 "e": e_l, "eps": eps_l, "failed_cycle": failed, "violations": {"N": 0, "E": 0, "S": 0},
                                 "flags": {"any_defect": 0}, "failure_reason": None})
            if set_name == "validation":
                if c.arm in GRIDS or c.arm == "C+L":
                    continue
                _dump(os.path.join(root, job_name(c) + ".json"), meta, rows)
            else:
                _dump(os.path.join(root, f"{job_name(c)}_{set_name}.json"), dict(meta, set=set_name), rows)
        if key == "A_MOF-303" and c.size == "full" and c.arm == "U":     # the decoder-only floor, OOD set
            rows = [{"floor": "U", "trajectory": t, "seed": c.seed, "set": "ood", "e": [0.01] * 30,
                     "eps": [0.01] * 30, "e_fields": [[0.01, 0.01, 0.01]] * 30} for t in range(24)]
            _dump(os.path.join(root, f"{ae_job_name(c)}_floor_ood.json"),
                  {"kind": "decoder_floor", "system": "A", "material": "MOF-303", "size": "full",
                   "seed": c.seed, "set": "ood"}, rows)
    choice = {k: {"decoder": "mlp", "d": 32} for k in KEYS}
    choice.update(decoder or {})
    with open(os.path.join(root, "decoder_choice.json"), "w") as f:
        json.dump(choice, f)
    with open(os.path.join(root, "h3a_gate.json"), "w") as f:
        json.dump({k: h3a for k in KEYS} if isinstance(h3a, str) else h3a, f)
    with open(os.path.join(root, "reference_gate.json"), "w") as f:
        json.dump({k: "pass" for k in KEYS}, f)
    if power:
        with open(os.path.join(root, "power.json"), "w") as f:
            json.dump({"power": {h: {"0.8": {"power": 0.81}, "1.0": {"power": 0.01}} for h in ("H1", "H2", "H5")},
                       "H4_tost_power": {str(margin): 0.85}, "h4_margin": margin}, f)
    if cost is not None:
        with open(os.path.join(root, "cost.json"), "w") as f:
            json.dump(cost, f)
    return root


def analyse(root):
    from p3b.stats.analysis import analyse as run
    return run(root, draws=DRAWS)


ALL_S = {"S": 0.5}
FAST_S_COST = {k: {"S": 100.0, **{f"C@{g}": 10.0 for g in GRIDS["C"]}, "C+L": 5.0} for k in KEYS}


@pytest.fixture(scope="module")
def null_precise(tmp_path_factory):
    return analyse(make_world(str(tmp_path_factory.mktemp("null_precise"))))


@pytest.fixture(scope="module")
def decisive(tmp_path_factory):
    f = {k: {"S": 0.5, **{f"C@{g}": 2.0 for g in GRIDS["C"]}, "C+L": 2.0} for k in KEYS}
    return analyse(make_world(str(tmp_path_factory.mktemp("decisive")), factors=f, cost=FAST_S_COST))


# ---- (a) null worlds ---------------------------------------------------------------------------------
def test_null_precise_lands_on_row_8a(null_precise):
    p = null_precise["systems"]["A_MOF-303"]
    assert p["tests"]["H1"]["word"] == "REFUTED"            # ratio interval tight around 1, entirely above 0.8
    assert p["tests"]["H2"]["word"] == "REFUTED"
    assert p["tests"]["H4"]["word"] == "EQUIVALENT"
    assert p["h3a"] == "pass"
    assert p["headline"]["row"] == "8a"
    # an EQUIVALENT H4 prints its margin (PREREG 8)
    assert p["headline"]["sentence"].startswith("Structure buys admissibility only (accuracy equivalent within ±10 %).")
    assert p["headline"]["sentence"].rstrip(".").endswith("unresolved against the coarse solver")  # no cost.json


def test_null_precise_holm_family_and_levels(null_precise):
    p = null_precise["systems"]["A_MOF-303"]
    fam = p["holm"]
    assert set(fam["family"]) == {"H1", "H2", "H4"} and fam["alpha"] == 0.05
    levels = sorted(v["alpha_h"] for v in fam["levels"].values())
    assert levels == pytest.approx([0.05 / 3, 0.05 / 2, 0.05])
    h1 = p["tests"]["H1"]
    assert h1["alternative"] == "less" and h1["statistic"] == "eps_50" and h1["set"] == "long_test"
    assert h1["ci_level"] == pytest.approx(1 - 2 * h1["alpha_h"])
    assert h1["n_traj"] == 48 and h1["seeds"] == [0, 1, 2, 3, 4]
    assert p["tests"]["H4"]["margin"] == pytest.approx(1.10)
    # replication and system B are tested at alpha 0.05 without Holm (PREREG 0, 7)
    r = null_precise["systems"]["A_Al-fumarate"]["tests"]["H1"]
    assert r["alpha_h"] == 0.05 and r["holm_family"] is None and r["seeds"] == [0, 1, 2]


def test_null_noisy_lands_on_row_14_with_power(tmp_path):
    res = analyse(make_world(str(tmp_path / "noisy"), sigma=2.5, sigma_seed=0.0, seed=3))
    p = res["systems"]["A_MOF-303"]
    assert p["tests"]["H1"]["word"] == "INCONCLUSIVE"
    assert p["tests"]["H2"]["word"] == "INCONCLUSIVE"
    assert p["tests"]["H4"]["word"] == "INCONCLUSIVE"
    assert p["headline"]["row"] == "14"
    assert p["headline"]["sentence"].startswith("No measurable benefit at this power")
    assert p["tests"]["H1"]["power"] == pytest.approx(0.81)
    assert "0.81" in p["headline"]["sentence"]


# ---- (b) S decisive everywhere -----------------------------------------------------------------------
def test_decisive_lands_on_row_2_with_attribution_and_coarse(decisive):
    p = decisive["systems"]["A_MOF-303"]
    assert p["tests"]["H1"]["word"] == "SUPPORTED" and p["tests"]["H2"]["word"] == "SUPPORTED"
    assert p["tests"]["H4"]["word"] == "S BETTER"
    hd = p["headline"]
    assert hd["row"] == "2" and hd["carrying"] == ["H1", "H2"]
    assert hd["sentence"].startswith("Structure pays in long-horizon stability and data efficiency.")
    for label in ("the constraint (H1, H2)", "the constraint in training (H1, H2)",
                  "fixed physical potentials (H1, H2)",
                  "H1: second isotherm CONSISTENT, system B CONSISTENT",
                  "H2: second isotherm CONSISTENT, system B CONSISTENT"):
        assert label in hd["sentence"]
    assert hd["sentence"].endswith("useful against the coarse solver.")
    assert p["coarse"]["statement"] == "useful against the coarse solver"
    assert decisive["replication"]["H1"] == {"second isotherm": "CONSISTENT", "system B": "CONSISTENT"}
    assert decisive["replication"]["H4"] == {"second isotherm": "CONSISTENT", "system B": "CONSISTENT"}


def test_decisive_replication_and_b_words(decisive):
    for key in ("A_Al-fumarate", "B"):
        t = decisive["systems"][key]["tests"]
        assert t["H1"]["word"] == "SUPPORTED" and t["H2"]["word"] == "SUPPORTED" and t["H4"]["word"] == "S BETTER"
    # system B's S-L has 3 seeds against S's 5: compared on the common seeds
    b = decisive["systems"]["B"]["attribution"]["H1"]["S vs S-L"]
    assert b["seeds"] == [0, 1, 2] and b["beats"] is True
    # the replication has no S-L cells: the contrast is not run, not counted as beaten
    assert decisive["systems"]["A_Al-fumarate"]["attribution"]["H1"]["S vs S-L"] is None


def test_decisive_coarse_needs_throughput(tmp_path):
    f = {k: {"S": 0.5, **{f"C@{g}": 2.0 for g in GRIDS["C"]}, "C+L": 2.0} for k in KEYS}
    slow = {k: {"S": 1.0, **{f"C@{g}": 10.0 for g in GRIDS["C"]}, "C+L": 5.0} for k in KEYS}
    res = analyse(make_world(str(tmp_path / "slow"), factors=f, cost=slow))
    assert res["systems"]["A_MOF-303"]["coarse"]["statement"] == "unresolved against the coarse solver"


def test_coarse_noninferior_when_c_matches_s_and_is_faster(tmp_path):
    fast_c = {k: {"S": 1.0, **{f"C@{g}": 10.0 for g in GRIDS["C"]}, "C+L": 5.0} for k in KEYS}
    res = analyse(make_world(str(tmp_path / "cfast"), cost=fast_c))
    assert res["systems"]["A_MOF-303"]["coarse"]["statement"] == \
        "a coarse consistent solver makes the learned model unnecessary for this system"


# ---- (c) mixed ---------------------------------------------------------------------------------------
def test_mixed_primary_decisive_replication_null_is_demoted(tmp_path):
    f = {"A_MOF-303": ALL_S, "B": ALL_S}
    res = analyse(make_world(str(tmp_path / "mixed"), factors=f))
    p = res["systems"]["A_MOF-303"]
    assert res["systems"]["A_Al-fumarate"]["tests"]["H1"]["word"] == "REFUTED"
    assert res["replication"]["H1"] == {"second isotherm": "INCONSISTENT", "system B": "CONSISTENT"}
    hd = p["headline"]
    assert hd["row"] == "2"
    assert hd["sentence"].startswith("Structure helps in one setting in long-horizon stability and data efficiency")
    assert "stability holds in system A (MOF-303), system B" in hd["sentence"]
    assert "H1: second isotherm INCONSISTENT, system B CONSISTENT" in hd["sentence"]


# ---- (d) gate failures -------------------------------------------------------------------------------
def test_competence_gate_failure_gives_row_1(tmp_path):
    res = analyse(make_world(str(tmp_path / "comp"), factors={k: ALL_S for k in KEYS},
                             competence={"A_MOF-303": {"S": 0.2}}))
    p = res["systems"]["A_MOF-303"]
    assert p["gates"]["failed"] is True
    assert p["gates"]["competence"]["outcome"] == "structure prevents a competent fit"
    assert p["headline"]["row"] == "1"
    assert p["headline"]["sentence"] == "structure prevents a competent fit"
    assert p["tests"] == {}                                  # no comparison after a failed gate (PREREG 5)
    # the other systems still run; the primary's words are NOT TESTABLE for the consistency table
    assert res["systems"]["B"]["headline"]["row"] == "2"
    assert res["replication"]["H1"]["second isotherm"] == "NOT INFORMATIVE"


def test_decoder_gate_failure_gives_row_1(tmp_path):
    res = analyse(make_world(str(tmp_path / "dec"), factors={k: ALL_S for k in KEYS},
                             decoder={"B": {"not_testable": True}}))
    b = res["systems"]["B"]
    assert b["headline"]["row"] == "1" and b["headline"]["sentence"] == "not testable"
    assert res["replication"]["H1"]["system B"] == "NOT INFORMATIVE"
    assert res["systems"]["A_MOF-303"]["headline"]["row"] == "2"


def test_both_competence_failures(tmp_path):
    res = analyse(make_world(str(tmp_path / "both"), competence={"A_MOF-303": {"S": 0.3, "U": 0.3}}))
    assert res["systems"]["A_MOF-303"]["headline"]["sentence"] == "two incompetent models"


# ---- (e) missing and failed cells --------------------------------------------------------------------
def test_missing_and_failed_cells(tmp_path):
    res = analyse(make_world(str(tmp_path / "miss"), drop={("A_MOF-303", "S", 32, 4)},
                             fail={("A_MOF-303", "S", "full", 0): 30}))
    p = res["systems"]["A_MOF-303"]
    assert p["tests"]["H2"]["word"] == "NOT TESTABLE"
    assert "S" in p["tests"]["H2"]["reason"] and "[4]" in p["tests"]["H2"]["reason"]
    assert {"key": "A_MOF-303", "arm": "S", "size": 32, "set": "long_test", "missing_seeds": [4]} in res["missing"]
    assert p["holm"]["p"]["H2"] == 1.0                       # a not-testable hypothesis keeps k, with p = 1
    # seed 0 of S is capped at 0.5 from cycle 30: the ratio is near 1.9, but a third of the pigeonhole draws
    # leave seed 0 out, so the interval reaches 1: REFUTED, not REVERSED (one failed seed of five is not a
    # significant reversal under the crossed bootstrap of PREREG 6 (b))
    h1 = p["tests"]["H1"]
    assert h1["word"] == "REFUTED" and h1["ratio"] > 1.5 and 0.8 < h1["ci_ratio"][0] <= 1.0
    assert p["tests"]["H4"]["word"] == "EQUIVALENT"          # cycles 1-6 are before the failure
    assert p["headline"]["row"] == "14"


# ---- H6 and the CLI ------------------------------------------------------------------------------------
def test_h6_from_regret_file(tmp_path):
    root = make_world(str(tmp_path / "h6"), factors={k: ALL_S for k in KEYS})
    reg = {"U": {str(s): [0.20 + 0.01 * i for i in range(8)] for s in range(5)},
           "S": {str(s): [0.0] * 8 for s in range(5)}}
    with open(os.path.join(root, "h6_regret.json"), "w") as f:
        json.dump({"regret": reg}, f)
    h6 = analyse(root)["systems"]["A_MOF-303"]["tests"]["H6"]
    assert h6["word"] == "SUPPORTED" and h6["n_units"] == 8 and h6["p"] == pytest.approx(1 / 256)


def test_cli_writes_json(tmp_path, capsys):
    root = make_world(str(tmp_path / "cli"))
    sys.path.insert(0, ROOT)
    from scripts.analyse import main
    out = str(tmp_path / "out.json")
    assert main([root, out, "--draws", str(DRAWS)]) == 0
    with open(out) as f:
        res = json.load(f)
    assert res["systems"]["A_MOF-303"]["headline"]["row"] == "8a"
    assert "A_MOF-303" in capsys.readouterr().out


# ---- reads nothing outside the results directory ---------------------------------------------------------
_SEEN = {"on": False, "paths": []}


def _hook(event, args):
    if _SEEN["on"] and event in ("open", "os.listdir", "os.scandir", "glob.glob", "os.walk"):
        p = args[0] if args else None
        if isinstance(p, (str, bytes, os.PathLike)):
            _SEEN["paths"].append(os.fsdecode(p))


def test_reads_only_the_results_dir(tmp_path):
    root = make_world(str(tmp_path / "ro"))
    analyse(root)                                            # every lazy import done before watching
    sys.addaudithook(_hook)
    _SEEN["on"], _SEEN["paths"] = True, []
    try:
        analyse(root)
    finally:
        _SEEN["on"] = False
    base = os.path.realpath(root)
    assert _SEEN["paths"], "the hook saw no file access"
    outside = [p for p in _SEEN["paths"] if not os.path.realpath(p).startswith(base)]
    assert outside == []
