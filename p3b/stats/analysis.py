"""The confirmatory analysis of Paper 3B, end to end (PREREG_P3B_draft.md Sections 5 to 8).

`analyse(results_dir)` reads only files under `results_dir` and returns, per system and material
("A_MOF-303" primary, "A_Al-fumarate" replication, "B"): the gates of Section 5, H3a, every test of
Section 6 that the per-cell outputs allow, the attribution labels, the coarse-solver statement, the
secondary contrasts, the Section 7 consistency words and the Section 8 headline row with its composed
sentence. The statistics are the building blocks of p3b.stats.tests and p3b.stats.words; nothing here
re-derives a test.

Inputs under `results_dir` (any depth for the per-cell files, top level for the others):
- per-cell results files {"meta", "rows"} as p3b.train.cells writes them: train_cell's <job>.json (the
  validation rows), evaluate_cell's and the solver cells' <job>_<set>.json, floor_cell's
  <ae job>_floor_<set>.json (meta kind "decoder_floor"). Cells are identified by meta (system, material,
  size) and by each row's arm, set, seed and trajectory, never by file name;
- decoder_choice.json (scripts/decoder_choice.py), h3a_gate.json ({key: "pass" | "defect"}, the file
  kaggle/train_chunk.py reads) and reference_gate.json ({key: "pass" | "fail"}): required;
- power.json (scripts/power_sim.py): the H4 margin and each rule's power; without it m = 1.10, the
  registered value, and the output says so;
- cost.json ({key: {arm: batched throughput}}) for the coarse-solver statement; without it neither
  claim against the coarse solver can be printed;
- h6_regret.json ({"regret": {arm: {seed: [regret per scenario]}}}) for H6; without it H6 is not computed.
No writer exists yet for reference_gate.json, cost.json and h6_regret.json: their formats are defined here.

The choices made where the PREREG is silent or ambiguous are listed, with line numbers, in AMBIGUITIES
and copied into every result.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from p3b.pilot.rules import pilot_key
from p3b.stats import words as W
from p3b.stats.tests import hodges_lehmann, holm, pigeonhole_bootstrap, signed_rank, tost

KEYS = ("A_MOF-303", "A_Al-fumarate", "B")
PRIMARY, REPL, SYS_B = KEYS
ALPHA = 0.05
M_REGISTERED = 1.10              # PREREG 6, H4
COARSE_MARGIN = 1.10             # PREREG 6, arm C, C+L and cost
COMPETENCE = 0.10                # PREREG 5.2
DECODER_FIELD = 0.02             # PREREG 5.1
DRAWS = 10_000                   # PREREG 6 (b)
BOOT_SEED = 0                    # not registered (AMBIGUITIES)
C_GRIDS = ("C@16", "C@32", "C@64", "C@128")
PROJECTED = ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")
H1_CYCLE = {60: 50, 40: 30}      # PREREG 2, data-cost contingency step 2
REPL_CUT = 24                    # PREREG 2, contingency step 4 (the replication long test)

# (set, size, metric, cycles): cycles is "H1" (cycle 50, or 30 after contingency step 2), an int, or a range
STATS = {"H1": ("long_test", "full", "eps", "H1"),
         "H2": ("long_test", 32, "e", (1, 6)),
         "H4": ("long_test", "full", "e", (1, 6)),
         "H5": ("ood", "full", "eps", 20),
         "e_50": ("long_test", "full", "e", "H1")}
STAT_NAME = {"H1": "eps_50", "H2": "mean e_1..6 (size 32)", "H4": "mean e_1..6", "H5": "eps_20",
             "e_50": "e_50"}

AMBIGUITIES = [
    "L391-392, L400-403: (a) 'at alpha_h (Holm-adjusted)' is read as rejection by Holm step-down "
    "(p.stats.tests.holm), so a hypothesis step-down did not reach fails (a); L401-403 give it only the "
    "REFUTED interval at its would-be level, which this reading matches.",
    "L417-422, L47: H4's p-value in the Holm family is the TOST p (the larger of its two one-sided p); "
    "EQUIVALENT = Holm rejection of it (p <= alpha_h). p3b.stats.tests.tost decides with p < alpha; the "
    "analysis uses <= throughout, as holm does.",
    "L419-420: when H4 is demoted the PREREG does not say whether the Holm family shrinks; read as Holm "
    "over H1 and H2 (k = 2), H4 printed 'unresolved' with its TOST reported at alpha 0.05. "
    "scripts/power_sim.py computes H1/H2 power at alpha/3 in either case.",
    "L388-389, L394-397: the log ratio is formed per seed index (the arms of one seed share one "
    "autoencoder, p3b/train/cells.py); two learned arms with different seed counts (B: S 5, S-L 3; U-long, "
    "FNO, C+L 3) are compared on their common seeds; a deterministic solver arm (C, MUSCL-C) is broadcast "
    "over the other arm's seeds. The PREREG does not say how unequal seed counts are paired.",
    "L462-473: the statistic of the attribution tests is not stated; read as the statistic of each "
    "hypothesis carrying the row (rows 2-7: H1 eps_50 and/or H2 e at size 32; rows 9, 12: H4's statistic), "
    "labels marked with the hypotheses they hold for. 'EQUIVALENT by the H4 TOST with the H4 margin' is "
    "read as the TOST procedure with margin m at alpha 0.05 on that same statistic; the other reading "
    "(S against U+F on H4's own statistic) is not used.",
    "L467-468, L419-420: with H4 demoted no margin is registered, so S against U+F is never EQUIVALENT.",
    "L475-483: the coarse-solver test is not named. Read as the one-sided signed-rank test (6 (a)) of the "
    "seed-averaged log ratios at alpha 0.05: superiority log(S/X) < 0 without margin, non-inferiority "
    "log(X/S) < log 1.10; Holm over the C grids and C+L separately per metric and direction; both "
    "eps_50 and e_50 (B: eps_Q,50), long test, full data. Throughput is not in the per-cell outputs "
    "(cost.json); without it no claim is printed. The two claims are not mutually exclusive when S and a "
    "grid have equal throughput and 1 < err_X/err_S < 1.10 (words.coarse_solver_statement then raises).",
    "L364-368, L354: the competence gate's set and aggregation are not stated; read as the validation set "
    "(the in-distribution set evaluated before any test set opens), the mean over trajectories and seeds "
    "of mean e_1..6, per arm, per system and material. The sets table (L207) lists validation's use as "
    "the decoder gate and H3a only.",
    "L544: row 1 prints 'the gate outcome only'. The reference gate (5.3) has no registered outcome words "
    "('reference gate failed' is printed); the decoder gate's is 'not testable' (L301); no comparison is "
    "computed for a system whose gate failed (L354), and its words count as NOT TESTABLE in Section 7.",
    "L429-436, L552, L555 against the code: cells.evaluate_cell opens a test set only when h3a_gate is "
    "'pass', yet rows 8b and 10b need test results with H3a = defect. The analysis accepts 'defect'.",
    "L436: defects first seen on a test set are reported (test_set_defects) and do not change H3a.",
    "L409, L51, L438-439: H3b gets the H1 words 'on rho', but those words test a ratio <= 0.8 and an "
    "interval of a ratio, undefined for a correlation; and no per-trajectory balance drift is stored in "
    "the per-cell rows (p3b/eval/evaluate.py). H3b is not computed.",
    "L452-457: H6 does not say whether the 0.01 floor is applied per seed or to seed-averaged regrets; "
    "read as per-seed log floored ratios, paired by seed, seed-averaged per scenario (as H1). No H6 "
    "writer exists; the input format is defined here.",
    "L441-442: the OOD decoder check needs all 5.1 criteria; only the per-field nRMSE is in the floor "
    "files (round-trip floor rows), so only that part is checked.",
    "L191-192: R-H1/R-H2 stratified by RH_ads need RH_ads and the step RH per trajectory, not in the rows: "
    "not computed.",
    "No rule covers a missing cell (a training or evaluation that never produced its file) or a missing "
    "trajectory: the test is NOT TESTABLE, listed in 'missing', with p = 1 in the Holm family (k unchanged). "
    "Failed rollouts are analysed as stored, capped at 0.5 (L327-328).",
    "L219-222: the contingency steps applied are recorded in no results file; H1's cycle is inferred from "
    "the stored cycles (60 -> 50, 40 -> 30) and the replication long test may hold 24 trajectories.",
    "L418-420: one margin m (power.json, from A-primary's SDs) is used for R-H4 and B-H4.",
    "L398: the bootstrap's random seed is not registered; seed 0 and 10,000 draws for every interval.",
    "L532-571: the decision list is registered for the primary only; the replication and system B rows "
    "apply the same list descriptively, without consistency qualifiers.",
    "A zero error makes the log ratio undefined; such a test is NOT TESTABLE.",
    "L54-55: R- and B- tests at alpha 0.05 without Holm; their H4 EQUIVALENT at 0.05.",
    "L561-564: consistency qualifiers are printed for each [H] only, so rows 9 and 12 carry none although "
    "H4 has consistency words (Section 7).",
    "L485-491: secondary contrasts have 'intervals, no words' without a level or statistic: HL ratio with "
    "the 90 % pigeonhole interval on H1's, H2's and H4's statistics where both arms have cells.",
    "words.consistency_h4 returns INCONSISTENT for 'NOT TESTABLE'; the analysis passes INCONCLUSIVE there.",
]


class NotTestable(Exception):
    pass


# ---- reading ---------------------------------------------------------------------------------------
def _norm_size(s):
    return s if s == "full" else int(s)


def load_results(results_dir: str) -> dict:
    """Every per-cell row under results_dir, indexed {(key, size, arm, set): {seed: {trajectory: row}}};
    floor rows under ("floor", key, size, set); the top-level gate and input files by name. Two copies of
    one row with different values raise ValueError (a copy with equal values is ignored)."""
    idx, floors, files = {}, {}, {}
    root = os.path.abspath(results_dir)
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            if not n.endswith(".json"):
                continue
            path = os.path.join(dirpath, n)
            with open(path) as f:
                obj = json.load(f)
            if dirpath == root and not (isinstance(obj, dict) and "rows" in obj and "meta" in obj):
                files[n] = obj
                continue
            if not (isinstance(obj, dict) and "rows" in obj and "meta" in obj):
                continue
            meta = obj["meta"]
            key = pilot_key(meta["system"], meta.get("material"))
            size = _norm_size(meta["size"])
            for r in obj["rows"]:
                if meta.get("kind") == "decoder_floor":
                    d = floors.setdefault((key, size, r.get("set", meta.get("set")), r["floor"]), {})
                else:
                    d = idx.setdefault((key, size, r["arm"], r["set"]), {})
                seed_d = d.setdefault(int(r["seed"]), {})
                t = int(r["trajectory"])
                if t in seed_d and (seed_d[t].get("e"), seed_d[t].get("eps")) != (r.get("e"), r.get("eps")):
                    raise ValueError(f"{path}: two different rows for {key} {size} {r.get('arm')} seed "
                                     f"{r['seed']} trajectory {t}")
                seed_d[t] = r
    return {"rows": idx, "floors": floors, "files": files}


def expected_cells(cell_list=None) -> dict:
    """{(key, size, row arm): sorted seeds} of the registered design (p3b.train.cells.cells), with
    U+proj and U+F+proj as their own row arms and the solver grids as C@16..C@128, MUSCL-C@32, @64."""
    if cell_list is None:
        from p3b.train.cells import cells
        cell_list = cells()
    out = {}
    for c in cell_list:
        key = pilot_key(c.system, c.material)
        if c.arm == "C":
            arms = list(C_GRIDS)
        elif c.arm == "MUSCL-C":
            arms = ["MUSCL-C@32", "MUSCL-C@64"]
        else:
            arms = [c.arm, *c.evaluate_also]
        for a in arms:
            out.setdefault((key, c.size, a), set()).add(c.seed)
    return {k: sorted(v) for k, v in out.items()}


def _n_expected(key, set_name):
    from p3b.design import SET_SIZES
    design = {PRIMARY: "A_primary", REPL: "A_replication", SYS_B: "B"}[key]
    return SET_SIZES[(design, set_name)][0]


# ---- values ----------------------------------------------------------------------------------------
class _Data:
    def __init__(self, loaded, expected):
        self.rows, self.floors, self.files = loaded["rows"], loaded["floors"], loaded["files"]
        self.expected = expected
        self.missing = []

    def has(self, key, size, arm):
        return (key, size, arm) in self.expected

    def matrix(self, key, arm, stat):
        """(seeds, errors (n_traj, n_seed), design indices) of one arm for one statistic; NotTestable
        when an expected seed or trajectory is missing."""
        set_name, size, metric, cyc = STATS[stat]
        want = self.expected[(key, size, arm)]
        got = self.rows.get((key, size, arm, set_name), {})
        miss = [s for s in want if s not in got]
        if miss:
            entry = {"key": key, "arm": arm, "size": size, "set": set_name, "missing_seeds": miss}
            if entry not in self.missing:
                self.missing.append(entry)
            raise NotTestable(f"{arm} ({size}, {set_name}): seeds {miss} missing")
        n_exp = _n_expected(key, set_name)
        cols, design = [], None
        for s in want:
            trajs = got[s]
            n = len(trajs)
            ok_n = n == n_exp or (key == REPL and set_name == "long_test" and n == REPL_CUT)
            if not ok_n or set(trajs) != set(range(n)):
                entry = {"key": key, "arm": arm, "size": size, "set": set_name, "seed": s,
                         "trajectories_present": n, "expected": n_exp}
                if entry not in self.missing:
                    self.missing.append(entry)
                raise NotTestable(f"{arm} ({size}, {set_name}) seed {s}: {n} of {n_exp} trajectories")
            rows = [trajs[t] for t in range(n)]
            vals = []
            for r in rows:
                x = r[metric]
                if cyc == "H1":
                    if len(x) not in H1_CYCLE:
                        raise NotTestable(f"{arm}: {len(x)} stored cycles, H1's cycle undefined")
                    vals.append(x[H1_CYCLE[len(x)] - 1])
                elif isinstance(cyc, int):
                    vals.append(x[cyc - 1])
                else:
                    vals.append(float(np.mean(x[cyc[0] - 1:cyc[1]])))
            cols.append(vals)
            di = [r.get("design_index", t) for t, r in enumerate(rows)]
            if design is not None and di != design:
                raise NotTestable(f"{arm}: seeds hold different trajectories")
            design = di
        return list(want), np.asarray(cols, float).T, design

    def log_ratio(self, key, arm, against, stat):
        """(seeds, values (n_traj, n_seed)) of log(err_arm / err_against), per seed index; a
        deterministic solver arm is broadcast; unequal learned seed sets use their common seeds."""
        sa, ea, da = self.matrix(key, arm, stat)
        sb, eb, db = self.matrix(key, against, stat)
        if da != db:
            raise NotTestable(f"{arm} and {against} hold different trajectories")
        if np.any(ea <= 0) or np.any(eb <= 0):
            raise NotTestable("a zero error makes the log ratio undefined")
        det_a, det_b = arm.startswith(("C@", "MUSCL-C@")), against.startswith(("C@", "MUSCL-C@"))
        if det_b and not det_a:
            return sa, np.log(ea) - np.log(eb[:, :1])
        if det_a and not det_b:
            return sb, np.log(ea[:, :1]) - np.log(eb)
        common = [s for s in sa if s in sb]
        if not common:
            raise NotTestable(f"{arm} and {against} share no seed")
        ia = [sa.index(s) for s in common]
        ib = [sb.index(s) for s in common]
        return common, np.log(ea[:, ia]) - np.log(eb[:, ib])


def _f(x):
    return None if x is None else float(x)


def _dir_stats(values, draws, seed=BOOT_SEED):
    """Seed-averaged values, the one-sided signed-rank p (alternative "less": the arm better), HL and
    the pigeonhole bootstrap draws of HL (PREREG 6 (a), (b))."""
    x = values.mean(axis=1)
    p, n0 = signed_rank(x, alternative="less")
    return {"x": x, "p": float(p), "n_zeros": int(n0), "hl": float(hodges_lehmann(x)),
            "boot": pigeonhole_bootstrap(values, hodges_lehmann, draws=draws, seed=seed), "values": values}


def _interval(st, alpha_h):
    lo, hi = np.percentile(st["boot"], [100 * alpha_h, 100 * (1 - alpha_h)])
    return float(lo), float(hi)


def _variance(values):
    n_t, n_s = values.shape
    return W.variance_decomposition(values) if n_t > 1 and n_s > 1 else None


def _directional(st, alpha_h, a_holds, family, seeds, stat, arm, against):
    """The directional word (PREREG 6) from the statistics at level alpha_h."""
    lo, hi = _interval(st, alpha_h)
    ratio = math.exp(st["hl"])
    b_holds = hi < 0.0
    word = W.directional_word(a_holds, b_holds, ratio, (math.exp(lo), math.exp(hi)))
    return {"arm": arm, "against": against, "statistic": STAT_NAME.get(stat, stat), "set": STATS.get(stat, (None,))[0],
            "size": STATS.get(stat, (None, None))[1], "alternative": "less", "alpha_h": float(alpha_h), "holm_family": family,
            "p": st["p"], "n_zeros": st["n_zeros"], "a_holds": bool(a_holds), "hl_log": st["hl"],
            "ratio": ratio, "ci_level": 1 - 2 * alpha_h, "ci_log": [lo, hi],
            "ci_ratio": [math.exp(lo), math.exp(hi)], "b_holds": bool(b_holds), "word": word,
            "n_traj": int(st["values"].shape[0]), "seeds": seeds, "variance": _variance(st["values"])}


def _not_testable(reason, **kw):
    return {"word": "NOT TESTABLE", "reason": reason, **kw}


def _beats(data, key, arm, against, stat, draws):
    """'arm beats against' (PREREG 6, attribution): (a) and (b) at alpha 0.05; None if not run."""
    if not (data.has(key, STATS[stat][1], arm) and data.has(key, STATS[stat][1], against)):
        return None
    try:
        seeds, v = data.log_ratio(key, arm, against, stat)
    except NotTestable as e:
        return {"beats": False, "word": "NOT TESTABLE", "reason": str(e)}
    st = _dir_stats(v, draws)
    lo, hi = _interval(st, ALPHA)
    return {"beats": bool(st["p"] <= ALPHA and hi < 0.0), "p": st["p"], "n_zeros": st["n_zeros"],
            "ratio": math.exp(st["hl"]), "ci90_ratio": [math.exp(lo), math.exp(hi)], "seeds": seeds,
            "_x": st["x"]}


# ---- gates -----------------------------------------------------------------------------------------
def _gates(data, key):
    files = data.files
    for name in ("decoder_choice.json", "h3a_gate.json", "reference_gate.json"):
        if name not in files:
            raise FileNotFoundError(f"{name} is required in the results directory")
    out, outcomes = {}, []
    ref = files["reference_gate.json"].get(key)
    if ref not in ("pass", "fail"):
        raise ValueError(f"reference_gate.json: {key} is {ref!r}, not 'pass' or 'fail'")
    out["reference"] = ref
    if ref == "fail":
        outcomes.append("reference gate failed")
    dec = files["decoder_choice.json"].get(key)
    if dec is None or dec.get("needs_conv"):
        raise ValueError(f"decoder_choice.json: {key} has no decision ({dec!r})")
    out["decoder"] = "not testable" if dec.get("not_testable") else {"decoder": dec["decoder"], "d": dec["d"]}
    if dec.get("not_testable"):
        outcomes.append("not testable")
    comp = {}
    for arm in ("U", "S"):
        rows = data.rows.get((key, "full", arm, "validation"), {})
        vals = [float(np.mean(r["e"][:6])) for s in rows.values() for r in s.values()]
        comp[arm] = {"mean_e_1_6": float(np.mean(vals)) if vals else None, "seeds": sorted(rows),
                     "passed": (float(np.mean(vals)) <= COMPETENCE) if vals else None}
    u_ok, s_ok = comp["U"]["passed"], comp["S"]["passed"]
    if u_ok is None or s_ok is None:
        comp["outcome"] = "competence gate not computable: no validation rows for " + \
            ", ".join(a for a in ("U", "S") if comp[a]["passed"] is None)
    elif not u_ok and not s_ok:
        comp["outcome"] = "two incompetent models"
    elif not u_ok:
        comp["outcome"] = "only the structured model is competent"
    elif not s_ok:
        comp["outcome"] = "structure prevents a competent fit"
    else:
        comp["outcome"] = "pass"
    out["competence"] = comp
    if comp["outcome"] != "pass":
        outcomes.append(comp["outcome"])
    out["failed"] = bool(outcomes)
    out["outcomes"] = outcomes
    return out


# ---- one system --------------------------------------------------------------------------------------
def _margin(files):
    pw = files.get("power.json")
    if pw is None:
        return M_REGISTERED, "registered 1.10 (no power.json in the results directory)"
    m = pw.get("h4_margin", M_REGISTERED)
    return m, "power.json"


def _power(files, h, m=None):
    pw = files.get("power.json")
    if pw is None:
        return None
    if h == "H4":
        return pw.get("H4_tost_power", {}).get(str(m))
    return pw.get("power", {}).get(h, {}).get("0.8", {}).get("power")


def _h4(data, key, m, demoted, alpha_h=None, a_holds=None, pre=None):
    """H4 (PREREG 6): TOST at alpha_h with margin log m, S WORSE / S BETTER from the 90 % interval.
    Demoted (no margin up to 1.20 reached power 0.8): the word is "unresolved" and the TOST p is reported
    at the cap 1.20, descriptively."""
    if pre is None:
        seeds, v = data.log_ratio(key, "S", "U", "H4")
        x = v.mean(axis=1)
    else:
        seeds, v, x = pre
    log_m = math.log(m) if not demoted else math.log(1.20)
    t90 = tost(x, margin=log_m, alpha=ALPHA)
    eq = bool(a_holds) if a_holds is not None else t90["p"] <= ALPHA
    word = W.h4_word(eq and not demoted, t90["interval"], log_m, demoted=demoted)
    return {"arm": "S", "against": "U", "statistic": STAT_NAME["H4"], "set": "long_test", "size": "full",
            "test": "TOST (two paired one-sided t-tests)", "margin": None if demoted else float(m),
            "demoted": bool(demoted), "p": t90["p"], "alpha_h": _f(alpha_h if alpha_h is not None else ALPHA),
            "equivalent": bool(eq), "mean_log": t90["mean"], "ci90_log": list(t90["interval"]),
            "word": word, "n_traj": int(len(x)), "seeds": seeds, "variance": _variance(v)}


def _attribution_for(data, key, stat, m, demoted, draws):
    res = {}
    for x in ("U+F", "U+F+proj", "S-L", "U+proj"):
        res[f"S vs {x}"] = _beats(data, key, "S", x, stat, draws)
    res["U+F vs U"] = _beats(data, key, "U+F", "U", stat, draws)
    eq = None
    suf = res["S vs U+F"]
    if suf is not None and "_x" in suf and not demoted:
        t = tost(suf["_x"], margin=math.log(m), alpha=ALPHA)
        eq = {"p": t["p"], "equivalent": bool(t["p"] <= ALPHA), "ci90_log": list(t["interval"]), "margin": m}
    res["S vs U+F TOST"] = eq
    s_beats = {x: bool(res[f"S vs {x}"] and res[f"S vs {x}"]["beats"]) for x in ("U+F", "U+F+proj", "S-L")}
    uf = bool(res["U+F vs U"] and res["U+F vs U"]["beats"])
    res["labels"] = W.attribution(s_beats, uf, bool(eq and eq["equivalent"]))
    for v in res.values():
        if isinstance(v, dict):
            v.pop("_x", None)
    return res


def _coarse(data, key, draws):
    comps = [c for c in C_GRIDS + ("C+L",) if data.has(key, "full", c)]
    out = {"comparators": comps, "margin": COARSE_MARGIN, "alpha": ALPHA, "tests": {}}
    cost = (data.files.get("cost.json") or {}).get(key, {})
    sup, non = {}, {}
    for metric in ("H1", "e_50"):
        p_sup, p_non = {}, {}
        for c in comps:
            try:
                _, v = data.log_ratio(key, "S", c, metric)
            except NotTestable as e:
                out["tests"][f"{metric} {c}"] = {"word": "NOT TESTABLE", "reason": str(e)}
                p_sup[c], p_non[c] = 1.0, 1.0
                continue
            x = v.mean(axis=1)
            p_sup[c] = signed_rank(x, "less")[0]                                  # log(S/X) < 0
            p_non[c] = signed_rank(-x - math.log(COARSE_MARGIN), "less")[0]       # log(X/S) < log 1.10
            out["tests"][f"{metric} {c}"] = {"p_superior": p_sup[c], "p_noninferior": p_non[c],
                                             "hl_log_S_over_X": float(hodges_lehmann(x))}
        hs, hn = holm(p_sup, ALPHA) if p_sup else {}, holm(p_non, ALPHA) if p_non else {}
        sup[metric] = {c: hs[c][1] for c in comps}
        non[metric] = {c: hn[c][1] for c in comps}
        out["tests"][f"{metric} holm"] = {"superior": {c: list(hs[c]) for c in comps},
                                          "noninferior": {c: list(hn[c]) for c in comps}}
    thr_s = cost.get("S")

    def faster(a, b):
        return cost.get(a) is not None and cost.get(b) is not None and cost[a] >= cost[b]

    superior_all = bool(comps) and all(sup[m][c] for m in sup for c in comps) and all(faster("S", c) for c in comps)
    noninf_any = any(all(non[m][c] for m in non) and faster(c, "S") for c in comps)
    out["throughput"] = {"S": thr_s, **{c: cost.get(c) for c in comps}} if cost else None
    out["superior_to_all"], out["noninferior_any"] = superior_all, noninf_any
    out["statement"] = W.coarse_solver_statement(superior_all, noninf_any)
    return out


SECONDARY = [("P", "U"), ("P", "S"), ("S-M", "S"), ("S-Pi", "S"), ("U-long", "U"), ("FNO", "S"), ("FNO", "U"),
             ("MUSCL-C@32", "C@32"), ("MUSCL-C@64", "C@64"), ("U+proj", "U")]


def _secondary(data, key, draws):
    out = {}
    for arm, against in SECONDARY:
        for stat in ("H1", "H2", "H4"):
            size = STATS[stat][1]
            if not (data.has(key, size, arm) and data.has(key, size, against)):
                continue
            name = f"{arm} vs {against} {STAT_NAME[stat]}"
            try:
                seeds, v = data.log_ratio(key, arm, against, stat)
            except NotTestable as e:
                out[name] = {"word": "NOT TESTABLE", "reason": str(e)}
                continue
            st = _dir_stats(v, draws)
            lo, hi = _interval(st, ALPHA)
            out[name] = {"ratio": math.exp(st["hl"]), "ci90_ratio": [math.exp(lo), math.exp(hi)], "seeds": seeds}
    return out


def _h5(data, key, draws):
    try:
        seeds, v = data.log_ratio(key, "S", "U", "H5")
    except NotTestable as e:
        return _not_testable(str(e))
    r = _directional(_dir_stats(v, draws), ALPHA, None, None, seeds, "H5", "S", "U")
    r["a_holds"] = r["p"] <= ALPHA
    r["word"] = W.directional_word(r["a_holds"], r["b_holds"], r["ratio"], tuple(r["ci_ratio"]))
    rows = data.floors.get((key, "full", "ood", "U"))
    if rows:
        per_seed = {}
        for s, trajs in rows.items():
            ef = np.asarray([c for r_ in trajs.values() for c in r_["e_fields"]], float)
            per_seed[s] = [float(v) for v in ef.mean(axis=0)]
        ok = all(max(v) <= DECODER_FIELD for v in per_seed.values())
        r["ood_decoder"] = {"field_nrmse_by_seed": per_seed, "fields_pass": ok,
                            "outlet_and_balance": "not in the per-cell outputs; not checked"}
        r["interpretable"] = ok
    else:
        r["ood_decoder"], r["interpretable"] = None, None
    return r


def _h6(data, draws):
    f = data.files.get("h6_regret.json")
    if f is None:
        return {"word": "NOT COMPUTED", "reason": "no h6_regret.json in the results directory"}
    reg = f["regret"]
    seeds = sorted(set(reg["S"]) & set(reg["U"]), key=int)
    v = np.log(np.stack([W.h6_ratio(reg["S"][s], reg["U"][s]) for s in seeds], axis=1))
    st = _dir_stats(v, draws)
    r = _directional(st, ALPHA, st["p"] <= ALPHA, None, [int(s) for s in seeds], "H6", "S", "U")
    r.update(statistic="(r_S + 0.01) / (r_U + 0.01)", set="design scenarios", size="full",
             n_units=int(v.shape[0]), ties=int(st["n_zeros"]),
             expectation="expected INCONCLUSIVE with 8 scenarios (smallest one-sided p 1/256)",
             other_arms={a: reg[a] for a in reg if a not in ("S", "U")})
    r.pop("n_traj", None)
    return r


def _system(data, key, m, m_source, draws):
    out = {"gates": _gates(data, key), "tests": {}}
    h3a = data.files["h3a_gate.json"].get(key)
    if h3a not in ("pass", "defect"):
        raise ValueError(f"h3a_gate.json: {key} is {h3a!r}, not 'pass' or 'defect'")
    out["h3a"] = h3a
    if out["gates"]["failed"]:
        return out
    primary = key == PRIMARY
    demoted = m == "demoted"
    t = out["tests"]
    # H1, H2: directional statistics; H4: TOST p
    st, pre4, pvals = {}, None, {}
    for h in ("H1", "H2"):
        try:
            seeds, v = data.log_ratio(key, "S", "U", h)
            st[h] = (seeds, _dir_stats(v, draws))
            pvals[h] = st[h][1]["p"]
        except NotTestable as e:
            t[h] = _not_testable(str(e), arm="S", against="U", statistic=STAT_NAME[h])
            pvals[h] = 1.0
    try:
        seeds4, v4 = data.log_ratio(key, "S", "U", "H4")
        x4 = v4.mean(axis=1)
        pre4 = (seeds4, v4, x4)
        if not demoted:
            pvals["H4"] = tost(x4, margin=math.log(m), alpha=ALPHA)["p"]
    except NotTestable as e:
        t["H4"] = _not_testable(str(e), arm="S", against="U", statistic=STAT_NAME["H4"])
        if not demoted:
            pvals["H4"] = 1.0
    if primary:
        fam = holm(pvals, ALPHA)
        out["holm"] = {"family": sorted(fam), "alpha": ALPHA, "p": pvals,
                       "levels": {h: {"alpha_h": a, "rejected": r} for h, (a, r) in fam.items()}}
        level = {h: fam[h] for h in fam}
        family = sorted(fam)
    else:
        level = {h: (ALPHA, pvals[h] <= ALPHA) for h in pvals}
        family = None
    for h in ("H1", "H2"):
        if h in st:
            a_h, rej = level[h]
            t[h] = _directional(st[h][1], a_h, rej, family, st[h][0], h, "S", "U")
    if pre4 is not None:
        a_h, rej = level.get("H4", (ALPHA, None))
        t["H4"] = _h4(data, key, m, demoted, alpha_h=None if demoted else a_h,
                      a_holds=None if demoted else rej, pre=pre4)
        if not demoted:
            t["H4"]["holm_family"] = family
    t["H4"]["margin_source"] = m_source
    if primary:
        t["H5"] = _h5(data, key, draws)
        t["H6"] = _h6(data, draws)
        t["H3b"] = {"word": "NOT COMPUTED", "reason": "no per-trajectory balance drift in the per-cell rows; "
                    "the H1 words are undefined for rho (AMBIGUITIES)"}
        for h in ("H1", "H2", "H4", "H5"):          # INCONCLUSIVE is printed with the rule's power (PREREG 6)
            t[h]["power"] = _power(data.files, h, m)
    if key == REPL:
        t["stratified_by_RH"] = {"word": "NOT COMPUTED", "reason": "RH_ads and the step RH are not in the rows"}
    out["attribution"] = {h: _attribution_for(data, key, h, m, demoted, draws) for h in ("H1", "H2", "H4")}
    out["coarse"] = _coarse(data, key, draws)
    out["secondary"] = _secondary(data, key, draws)
    defects = {}
    for arm in PROJECTED:
        for (k, size, a, s), seeds in data.rows.items():
            if k == key and a == arm and s in ("long_test", "ood"):
                n = sum(int((r.get("flags") or {}).get("any_defect", 0)) for tr in seeds.values() for r in tr.values())
                if n:
                    defects[f"{arm} {size} {s}"] = n
    out["test_set_defects"] = defects
    cost = (data.files.get("cost.json") or {}).get(key)
    out["accuracy_cost"] = cost
    return out


# ---- headline --------------------------------------------------------------------------------------
def _word(sysres, h):
    if sysres["gates"]["failed"]:
        return "NOT TESTABLE"
    return sysres["tests"].get(h, {}).get("word", "NOT TESTABLE")


def _grouped(labels_by_h):
    order, where = [], {}
    for h, labels in labels_by_h:
        for lab in labels:
            if lab not in where:
                order.append(lab)
                where[lab] = []
            where[lab].append(h)
    return [f"{lab} ({', '.join(where[lab])})" for lab in order]


def _headline(sysres, m, consistency=None, power=None):
    if sysres["gates"]["failed"]:
        return {"row": "1", "carrying": [], "sentence": "; ".join(sysres["gates"]["outcomes"])}
    h1, h2 = _word(sysres, "H1"), _word(sysres, "H2")
    h4 = _word(sysres, "H4")
    h4 = "INCONCLUSIVE" if h4 == "NOT TESTABLE" else h4
    row, text = W.headline(False, h1, h2, h4, sysres["h3a"])
    if row == "14":
        pw = ", ".join(f"{h} {power[h]:.2f}" if power and power.get(h) is not None else f"{h} not simulated"
                       for h in ("H1", "H2", "H4"))
        return {"row": row, "carrying": [], "sentence": f"{text} (power of each rule: {pw})."}
    carry_word = "SUPPORTED" if row in ("2", "3", "4") else "SMALL" if row in ("5", "6", "7") else None
    carrying = [h for h, w in (("H1", h1), ("H2", h2)) if carry_word and W._base(w) == carry_word]
    att = sysres["attribution"]
    if row in ("2", "3", "4", "5", "6", "7"):
        labels = _grouped([(h, att[h]["labels"]) for h in carrying])
    elif row in ("9", "12"):
        labels = _grouped([("H4", att["H4"]["labels"])])
    else:
        labels = []
    cons = {h: consistency[h] for h in carrying} if consistency else {}
    mm = m if m != "demoted" else M_REGISTERED
    sentence = W.compose_headline(row, carrying, h1, h2, labels, cons, sysres["coarse"]["statement"],
                                  h4, mm)
    return {"row": row, "carrying": carrying, "sentence": sentence}


def analyse(results_dir: str, draws: int = DRAWS, expected: dict | None = None) -> dict:
    """The confirmatory analysis of every system from the files under results_dir (module docstring).
    draws: bootstrap draws (registered 10,000). expected: {(key, size, row arm): seeds}, by default the
    registered design (expected_cells)."""
    data = _Data(load_results(results_dir), expected or expected_cells())
    m, m_source = _margin(data.files)
    systems = {k: _system(data, k, m, m_source, draws) for k in KEYS}
    rep = {}
    for h in ("H1", "H2", "H4"):
        p = _word(systems[PRIMARY], h)
        o = {"second isotherm": _word(systems[REPL], h), "system B": _word(systems[SYS_B], h)}
        if h == "H4":
            fix = lambda w: "INCONCLUSIVE" if w == "NOT TESTABLE" else w  # noqa: E731
            rep[h] = {k: W.consistency_h4(fix(p), fix(w)) for k, w in o.items()}
        else:
            rep[h] = {k: W.consistency(p, w) for k, w in o.items()}
    cons = {h: (rep[h]["second isotherm"], rep[h]["system B"]) for h in ("H1", "H2")}
    power = {h: _power(data.files, h, m) for h in ("H1", "H2", "H4")}
    for k in KEYS:
        systems[k]["headline"] = _headline(systems[k], m, cons if k == PRIMARY else None,
                                           power if k == PRIMARY else None)
        if k != PRIMARY:
            systems[k]["headline"]["registered"] = False
    systems[PRIMARY]["headline"]["registered"] = True
    return {"systems": systems, "replication": rep, "missing": data.missing, "h4_margin": m,
            "h4_margin_source": m_source, "draws": draws, "bootstrap_seed": BOOT_SEED,
            "ambiguities": list(AMBIGUITIES)}
