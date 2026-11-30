"""The confirmatory analysis of Paper 3B, end to end (PREREG_P3B_draft.md Sections 5 to 8, and the analysis
specification of Section 6, pre-freeze revision R6, items 1 to 21, with the author's decisions on
the R6 review).

`analyse(results_dir)` reads only files under `results_dir` and returns, per system and material
("A_MOF-303" primary, "A_Al-fumarate" replication, "B"): the gates of Section 5, H3a, every test of
Section 6, the attribution labels, the coarse-solver statement, the secondary contrasts, the Section 7
consistency words and the Section 8 headline row with its composed sentence. The statistics are the building
blocks of p3b.stats.tests and p3b.stats.words.

Inputs under `results_dir` (any depth for the per-cell files, top level for the others):
- per-cell results files {"meta", "rows"} as p3b.train.cells writes them: train_cell's <job>.json (the
  validation rows), evaluate_cell's and the solver cells' <job>_<set>.json. Cells are identified by meta
  (system, material, size) and by each row's arm, set, seed and trajectory, never by file name. Optional row
  fields: "balance_drift_50" on U's long-test rows (H3b, items 7 and 21: the sum of absolute per-step residuals
  over cycle 50; the signed sum balance_drift_50_signed is not read); "RH_ads" and "RH_step" (the step RH at the
  trajectory's T_ads, p3b.materials.step_rh) on the replication's long-test rows (items 13 and 21). Written by
  p3b.eval.evaluate;
- required: decoder_choice.json (scripts/decoder_choice.py); h3a_gate.json ({key: "pass" | {"record": "defect",
  "fixes": the whole ladder ["halve h", "discrete-gradient integrator"]}}, item 6 and review M2 (R7: two
  rollout-only fixes; only rows of projected arms rolled out under the record's fixes are read, load_results);
  anything else is an input error); reference_gate.json ({key: "pass" |
  {"result": "fail", "criterion": str}}, item 5);
- optional, each test needing a missing one is NOT TESTABLE and the file is listed (item 9): power.json
  (scripts/power_sim.py: H4's margin m and each rule's power); decoder_gate_ood.json ({key: gate dict of
  p3b.latent.autoencoder.decoder_gate, or a list of them, one per study autoencoder}, item 8);
  h6_regret.json ({"regret": {arm: {seed: [regret per scenario]}}}, item 12); contingency.json
  ({"steps": [the Section 2 contingency steps applied]}, item 14); cost.json ({key: {arm: batched
  throughput}}, item 11; without it the statement is "unresolved against the coarse solver", and it is listed);
  pilot_values.json (scripts/pilot_rules.py: the R7 outcomes h_failed and K_failed, printed with their registered
  consequences, and the tau_S sensitivity's pilot values, R4).
Descriptive, without words (PREREG 6; author's decisions 2026-11-30): the three registered sensitivities (degraded
data, the next passing latent dimension, the plain-MSE autoencoder with its gate outcome; rows of arms "U|noise",
"S|d+", "S|aemse", ...), the decoder-only floor beside H1 and H5, and the tau_S sensitivity on every key.
Writers: h3a_gate.json, contingency.json, decoder_gate_ood.json and cost.json (with cost_latency.json, not read)
by p3b.records and scripts/records.py; reference_gate.json by scripts/check_reference_gate.py --record (every
criterion of 5.3, item 20); h6_regret.json by p3b.h6.write_regret (kaggle/h6_chunk.py --collect; null regrets are
NOT TESTABLE, item 9).

R6_ITEMS maps each choice the first version of this module had to make to the R6 item that fixes it; OPEN lists
what R6 still leaves to this code. Both are copied into every result.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from p3b.pilot.rules import pilot_key
from p3b.records import H3A_LADDER
from p3b.stats import words as W
from p3b.stats.tests import hodges_lehmann, holm, pigeonhole_bootstrap, signed_rank, tost

KEYS = ("A_MOF-303", "A_Al-fumarate", "B")
PRIMARY, REPL, SYS_B = KEYS
ALPHA = 0.05
M_REGISTERED = 1.10              # PREREG 6, H4
COARSE_MARGIN = 1.10             # PREREG 6, arm C, C+L and cost
COMPETENCE = 0.10                # PREREG 5.2
H3B_PERM = 10_000                # R6 item 7
STRATUM = 1.2                    # PREREG 2: RH_ads below / above 1.2 x the step RH at T_ads
DRAWS = 10_000                   # PREREG 6 (b)
BOOT_SEED = 0                    # R6 item 3
C_GRIDS = ("C@16", "C@32", "C@64", "C@128")
PROJECTED = ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")
H1_CYCLE = {60: 50, 40: 30}      # PREREG 2, data-cost contingency step 2
REPL_CUT = 24                    # PREREG 2, contingency step 4 (the replication long test)

# (set, size, metric, cycles): cycles is "H1" (cycle 50, or 30 after contingency step 2), an int, or a range
STATS = {"H1": ("long_test", "full", "eps", "H1"),
         "H2": ("long_test", 32, "e", (1, 6)),
         "H4": ("long_test", "full", "e", (1, 6)),
         "H5": ("ood", "full", "eps", 20),
         "e_50": ("long_test", "full", "e", "H1"),
         "competence": ("validation", "full", "e", (1, 6)),
         "H1@32": ("long_test", 32, "eps", "H1")}          # H1's metric at size 32 (the degraded-data sensitivity)
STAT_NAME = {"H1": "eps_50", "H2": "mean e_1..6 (size 32)", "H4": "mean e_1..6", "H5": "eps_20",
             "e_50": "e_50", "H1@32": "eps_50 (size 32)"}

FORMER = [  # (R6 item, the choice the first version made, PREREG line numbers of the draft before R6)
    (1, "(a) at alpha_h = rejection by Holm step-down (L391-392, L400-403)"),
    (1, "H4's Holm p is the TOST p; rejection p <= level, tost included (L417-422)"),
    (1, "H4 demoted: Holm over H1 and H2, k = 2 (L419-420)"),
    (2, "log ratio per seed index; common seeds for unequal counts; solver arms paired with every seed (L388-397)"),
    (10, "attribution on the carrying hypothesis's statistic; TOST with m at alpha 0.05 on it (L462-473)"),
    (10, "H4 demoted: S against U+F never EQUIVALENT (L467-468)"),
    (11, "coarse-solver test: signed-rank at 0.05, superiority without margin, non-inferiority log 1.10, Holm "
         "per metric and direction; throughput from cost.json; exclusive claims (L475-483)"),
    (4, "competence gate on the validation set, mean of mean e_1..6 per arm (L364-368)"),
    (5, "row 1 words of the reference, decoder and competence gates (L544)"),
    (6, "test sets open after H3a's final record, pass or defect (L429-436 against cells.evaluate_cell)"),
    (6, "defects first seen on a test set are reported and do not change H3a (L436)"),
    (7, "H3b: drift, Spearman rho, permutation p, 90 % interval, words with 0.3 (L409, L438-439)"),
    (12, "H6: floor per seed, seed-averaged log floored ratio per scenario (L452-457)"),
    (8, "H5: every 5.1 criterion on the OOD set (L441-442)"),
    (13, "R-H1/R-H2 stratified by RH_ads from the rows (L191-192)"),
    (9, "missing cell, trajectory or input file: NOT TESTABLE, listed; failed rollouts capped (L327-328)"),
    (14, "contingency steps recorded in contingency.json and checked (L219-222)"),
    (15, "one margin m for R-H4 and B-H4 (L418-420)"),
    (3, "bootstrap: 10,000 draws, seed 0 (L398)"),
    (15, "decision list registered for A-primary; R and B rows descriptive, no qualifiers (L532-571)"),
    (9, "a zero error: NOT TESTABLE"),
    (15, "R- and B- tests at alpha 0.05 without Holm (L54-55)"),
    (16, "rows 9 and 12 carry H4's consistency words (L561-564)"),
    (17, "secondary contrasts: exp(HL) with the 90 % pigeonhole interval on H1's, H2's, H4's statistics (L485-491)"),
    (18, "NOT TESTABLE counts as INCONCLUSIVE in Section 7 (words.consistency_h4)"),
]
R6_ITEMS = [{"item": i, "choice": t} for i, t in FORMER]

OPEN = [
    "Item 13: below = RH_ads < 1.2 RH_step, above = RH_ads >= 1.2 RH_step (RH_step from the rows, item 21); "
    "each stratum reports exp(HL) with its 90 % pigeonhole interval, descriptively.",
    "Item 11: superiority is log(S/X) < -log 1.10 (review M5); 'S not shown superior to that X' is read as S not "
    "superior to X in either metric (the stricter condition on the printed claim).",
    "Item 9: power.json missing makes H4 NOT TESTABLE (its margin m is unknown; p = 1 in Holm). The required "
    "gate files (decoder_choice, h3a_gate, reference_gate) still stop the analysis when absent: no system can be "
    "gated without them.",
    "Item 4/5: a competence gate missing any expected seed or trajectory of U or S (expected_cells) is printed as "
    "a gate failure 'competence gate not computable' (no registered words), with the missing cells listed.",
    "Item 7: H3b's error is U's own eps_50, seed-averaged per trajectory, as the drift; a failed U trajectory "
    "(drift None or non-finite, or a rollout failed by cycle 50) has drift +inf (review M3), so its seed average is "
    "+inf; rho >= 0.3 inclusive; SUPPORTED and SMALL need the 90 % interval's lower bound > 0 (review M4); the "
    "interval is the percentile interval of 10,000 trajectory resamples (numpy default_rng(0)).",
    "Item 8: with several study autoencoders per key in decoder_gate_ood.json, the check passes only if every "
    "one passes (5.1 'all seeds'); H5's word is still printed, with interpretable false and the note.",
    "Item 14: without contingency.json the file is listed as missing and the steps are inferred from the stored "
    "data (60 cycles: none; 40: step 2; a 24-trajectory replication long test: step 4).",
]


class NotTestable(Exception):
    pass


# ---- reading ---------------------------------------------------------------------------------------
def _norm_size(s):
    return s if s == "full" else int(s)


def load_results(results_dir: str) -> dict:
    """Every per-cell row under results_dir, indexed {(key, size, arm, set): {seed: {trajectory: row}}};
    floor rows under ("floor", key, size, set); the top-level gate and input files by name. Two copies of
    one row with different values raise ValueError (a copy with equal values is ignored). A projected arm's row
    rolled out under other H3a fixes than its key's record in h3a_gate.json (validation re-evaluations at an earlier
    ladder level; R7) is not read; a row without a ladder is kept."""
    from p3b.ladder import PROJECTED_ARMS
    idx, floors, files = {}, {}, {}
    root = os.path.abspath(results_dir)
    gate_fixes = {}
    gp = os.path.join(root, "h3a_gate.json")
    if os.path.exists(gp):
        with open(gp) as f:
            for k, v in json.load(f).items():
                gate_fixes[k] = list(v.get("fixes") or []) if isinstance(v, dict) else []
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
                arm_base = str(r.get("arm", "")).split("|")[0]
                if (meta.get("kind") != "decoder_floor" and arm_base in PROJECTED_ARMS and "ladder" in r
                        and key in gate_fixes and list((r["ladder"] or {}).get("fixes") or []) != gate_fixes[key]):
                    continue                                  # another ladder level than the record's (R7)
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


def expected_sensitivity_cells() -> dict:
    """{(key, size, row arm): seeds} of the registered descriptive sensitivities (p3b.train.cells.sensitivity_cells;
    row arms such as "S|noise")."""
    from p3b.train.cells import sensitivity_cells
    out = {}
    for c in sensitivity_cells():
        out.setdefault((pilot_key(c.system, c.material), c.size, c.arm), set()).add(c.seed)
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
        self.errors = []
        cont = self.files.get("contingency.json")
        if cont is None:
            self.missing.append({"file": "contingency.json"})
            self.steps = None
        else:
            self.steps = sorted(int(x) for x in cont.get("steps", []))

    def miss_file(self, name):
        if {"file": name} not in self.missing:
            self.missing.append({"file": name})

    def error(self, text):
        if text not in self.errors:
            self.errors.append(text)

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
            if self.steps is not None and key == REPL and set_name == "long_test":
                want_n = REPL_CUT if 4 in self.steps else n_exp
                if n != want_n:                                   # review minor 4: NOT TESTABLE, and an error
                    self.error(f"contingency.json (steps {self.steps}) expects {want_n} replication long-test "
                               f"trajectories; {arm} seed {s} stores {n}")
                    raise NotTestable(f"{arm} ({size}, {set_name}) seed {s}: {n} trajectories, contingency.json "
                                      f"(steps {self.steps}) expects {want_n}")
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
                    if self.steps is not None and set_name == "long_test":
                        want_c = 40 if 2 in self.steps else 60
                        if len(x) != want_c:
                            self.error(f"contingency.json (steps {self.steps}) expects {want_c} long-test cycles; "
                                       f"{key} {arm} stores {len(x)} cycles")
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

    def field(self, key, arm, size, set_name, name, none=None):
        """{seed: [row[name] per trajectory]} of an optional row field; NotTestable if a row lacks the key. A
        value None is kept as None when none is None, else replaced by `none`."""
        want = self.expected[(key, size, arm)]
        got = self.rows.get((key, size, arm, set_name), {})
        out = {}
        for s in want:
            if s not in got:
                raise NotTestable(f"{arm} ({size}, {set_name}): seed {s} missing")
            rows = [got[s][t] for t in sorted(got[s])]
            if any(name not in r for r in rows):
                raise NotTestable(f"{arm} ({size}, {set_name}) seed {s}: rows without {name}")
            if none is None and any(r[name] is None for r in rows):
                raise NotTestable(f"{arm} ({size}, {set_name}) seed {s}: {name} is null")
            out[s] = [float(none) if r[name] is None else float(r[name]) for r in rows]
        return out

    def rows_of(self, key, arm, size, set_name):
        """{seed: [row per trajectory]} as stored."""
        got = self.rows.get((key, size, arm, set_name), {})
        return {s: [got[s][t] for t in sorted(got[s])] for s in got}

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


def _tost(x, margin, alpha):
    """p3b.stats.tests.tost, with fewer than two trajectories NOT TESTABLE (review minor 6)."""
    if len(x) < 2:
        raise NotTestable("TOST needs at least two trajectories")
    return tost(x, margin=margin, alpha=alpha)


def _h3a_record(value, key):
    """(record, fixes) of a final H3a record (items 6, 22, 29): the bare string "pass"; {"record": "pass", "fixes":
    a prefix of the ladder in order} (a pass reached after fixes); {"record": "defect", "fixes": the whole ladder};
    (R7: the ladder is rollout-only, so there is no ceiling stop).
    Anything else raises ValueError (an input error)."""
    if value == "pass":
        return "pass", []
    if isinstance(value, dict):
        fixes = tuple(value.get("fixes") or ())
        prefix = fixes == tuple(H3A_LADDER)[:len(fixes)]
        if value.get("record") == "pass" and prefix:
            return "pass", list(fixes)
        if value.get("record") == "defect" and fixes == tuple(H3A_LADDER):
            return "defect", list(fixes)
    raise ValueError(f"h3a_gate.json: {key} is {value!r}; a final record is 'pass' or "
                     f"{{'record': 'defect', 'fixes': {list(H3A_LADDER)}}}")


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
    if ref == "pass":
        out["reference"] = "pass"
    elif isinstance(ref, dict) and ref.get("result") == "fail":
        out["reference"] = {"result": "fail", "criterion": ref.get("criterion")}
        outcomes.append(f"the reference gate failed: {ref.get('criterion')}")          # R6 item 5
    else:
        raise ValueError(f"reference_gate.json: {key} is {ref!r}, not 'pass' or a failure record")
    dec = files["decoder_choice.json"].get(key)
    if dec is None or dec.get("needs_conv"):
        raise ValueError(f"decoder_choice.json: {key} has no decision ({dec!r})")
    out["decoder"] = "not testable" if dec.get("not_testable") else {"decoder": dec["decoder"], "d": dec["d"]}
    if dec.get("not_testable"):
        outcomes.append("not testable")
    comp = {}
    for arm in ("U", "S"):                     # every expected seed and trajectory (review minor 2)
        try:
            if (key, "full", arm) not in data.expected:
                raise NotTestable(f"{arm} has no full-data cells in the design")
            seeds, e, _ = data.matrix(key, arm, "competence")
            mean = float(e.mean())
            comp[arm] = {"mean_e_1_6": mean, "seeds": seeds, "passed": mean <= COMPETENCE}
        except NotTestable as err:
            comp[arm] = {"mean_e_1_6": None, "seeds": None, "passed": None, "reason": str(err)}
    u_ok, s_ok = comp["U"]["passed"], comp["S"]["passed"]
    if u_ok is None or s_ok is None:
        comp["outcome"] = "competence gate not computable: " + \
            "; ".join(comp[a]["reason"] for a in ("U", "S") if comp[a]["passed"] is None)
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
    if pw is None or "h4_margin" not in pw:
        return None, "unknown: no power.json (h4_margin) in the results directory (R6 item 9)"
    return pw["h4_margin"], "power.json"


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
    t90 = _tost(x, log_m, ALPHA)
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
    if suf is not None and "_x" in suf and not demoted and m is not None:
        try:
            t = _tost(suf["_x"], math.log(m), ALPHA)
            eq = {"p": t["p"], "equivalent": bool(t["p"] <= ALPHA), "ci90_log": list(t["interval"]), "margin": m}
        except NotTestable as e:
            eq = {"word": "NOT TESTABLE", "reason": str(e), "equivalent": False}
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
    if "cost.json" not in data.files:
        data.miss_file("cost.json")                                   # review minor 1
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
            p_sup[c] = signed_rank(x + math.log(COARSE_MARGIN), "less")[0]        # log(S/X) < -log 1.10 (M5)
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
    # R6 item 11: X non-inferior in both metrics, at no lower throughput, and S not shown superior to X (in
    # either metric: the stricter reading, OPEN); so the two claims are exclusive
    noninf_any = any(all(non[m][c] for m in non) and faster(c, "S") and not any(sup[m][c] for m in sup)
                     for c in comps)
    out["throughput"] = {"S": thr_s, **{c: cost.get(c) for c in comps}} if cost else None
    out["superior_to_all"], out["noninferior_any"] = superior_all, noninf_any
    out["statement"] = W.coarse_solver_statement(superior_all, noninf_any)
    return out


# PREREG 6, Secondary contrasts (intervals, no words); U+proj against U, projection at rollout without training, is
# registered by R7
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


# ---- the descriptive sensitivities (PREREG 6; R1, R4, R7; author's decisions 2026-11-30, A) -----------------------
# kind: (name, the sensitivity's arms' suffix, the registered statistics, the contrasts (arm, against) by base arm)
SENSITIVITIES = [
    ("degraded data", "noise", ("H1@32", "H2"), (("S", "U"), ("S", "U+F"))),
    ("next latent dimension", "d+", ("H1", "H4"), (("S", "U"), ("S", "U+F"))),
    ("plain-MSE autoencoder", "aemse", ("H1", "H5"), (("S", "U"),)),
]


def _ratio(data, key, arm, against, stat, draws):
    """exp(HL) of the seed-averaged log ratios with its 90 % pigeonhole interval (no words); NotTestable as raised."""
    seeds, v = data.log_ratio(key, arm, against, stat)
    st = _dir_stats(v, draws)
    lo, hi = _interval(st, ALPHA)
    return {"ratio": math.exp(st["hl"]), "ci90_ratio": [math.exp(lo), math.exp(hi)], "seeds": seeds,
            "n_traj": int(v.shape[0])}


def _sensitivities(data, draws, key=PRIMARY) -> dict:
    """Each registered descriptive sensitivity of PREREG 6 on A-primary, descriptively: per contrast and registered
    statistic exp(HL) with its 90 % pigeonhole interval, beside the primary value of the same contrast (the design's
    arms at the statistic's size); no words. The plain-MSE autoencoder's decoder-gate outcome per seed (its rows'
    ae_gate_passed) is printed beside its results (R7). A sensitivity whose cells are not in the expected design is
    "not produced" (the latent-dimension sensitivity when no d above the chosen one passes the gate)."""
    out = {}
    for name, kind, stats, contrasts in SENSITIVITIES:
        arms = sorted({f"{a}|{kind}" for pair in contrasts for a in pair})
        size_of = {st: STATS[st][1] for st in stats}
        if not any(data.has(key, size_of[st], a) for st in stats for a in arms):
            reason = "its cells are not in the expected design"
            if kind == "d+":
                ch = (data.files.get("decoder_choice.json") or {}).get(key) or {}
                if "d" in ch and ch.get("d_next") is None:
                    reason = f"no latent dimension above d = {ch['d']} passes the full-data decoder gate"
            out[name] = {"not produced": reason}
            continue
        rep = {"statistics": [STAT_NAME[st] for st in stats], "contrasts": {}}
        for a, b in contrasts:
            for st in stats:
                sa, sb = f"{a}|{kind}", f"{b}|{kind}"
                label = f"{sa} vs {sb} {STAT_NAME[st]}"
                try:
                    r = _ratio(data, key, sa, sb, st, draws)
                except NotTestable as e:
                    r = {"not testable": str(e)}
                try:
                    r["primary"] = {"contrast": f"{a} vs {b}", **_ratio(data, key, a, b, st, draws)}
                except NotTestable as e:
                    r["primary"] = {"contrast": f"{a} vs {b}", "not testable": str(e)}
                rep["contrasts"][label] = r
        if kind == "aemse":
            passed = {}
            for (k, size, arm, set_name), seeds in data.rows.items():
                if k == key and arm in arms:
                    for sd, trajs in seeds.items():
                        vals = {r.get("ae_gate_passed") for r in trajs.values()} - {None}
                        if vals:
                            passed[str(sd)] = passed.get(str(sd), True) and all(vals)
            failed = sorted((sd for sd, ok in passed.items() if not ok), key=int)
            g = {"passed": dict(sorted(passed.items(), key=lambda x: int(x[0]))),
                 "all_passed": bool(passed) and not failed}
            if failed:
                g["note"] = (f"the plain-MSE autoencoder fails the decoder gate (PREREG 5.1) for seed(s) "
                             f"{', '.join(failed)}; its results are printed with that failure beside them (R7)")
            elif not passed:
                g["note"] = "no gate outcome recorded in the rows (ae_gate_passed)"
            rep["autoencoder_gate"] = g
        out[name] = rep
    return out


def _summary(vals) -> dict:
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "n_traj": int(v.size)}


def _stat_values(rows_by_seed, metric, cyc):
    """Per trajectory, the seed average of one statistic's value (rows {seed: {trajectory: row}})."""
    per = {}
    for trajs in rows_by_seed.values():
        for t, r in trajs.items():
            x = r[metric]
            if cyc == "H1":
                if len(x) not in H1_CYCLE:
                    continue
                val = x[H1_CYCLE[len(x)] - 1]
            elif isinstance(cyc, int):
                val = x[cyc - 1]
            else:
                val = float(np.mean(x[cyc[0] - 1:cyc[1]]))
            per.setdefault(int(t), []).append(float(val))
    return [float(np.mean(v)) for _, v in sorted(per.items())]


def _floor_report(data, key) -> dict:
    """The decoder-only floor (PREREG 6, R1) beside H1 and H5: per floor ("U": the round trip; "projected": one
    projected step per snapshot interval) the mean and median over trajectories of the seed-averaged statistic, beside
    U's and S's (descriptive; never removed by the reduction order)."""
    out = {}
    for h in ("H1", "H5"):
        set_name, size, metric, cyc = STATS[h]
        rep = {"statistic": STAT_NAME[h], "set": set_name, "size": size, "floor": {}, "arms": {}}
        for fl in ("U", "projected"):
            rows = data.floors.get((key, size, set_name, fl))
            vals = _stat_values(rows, metric, cyc) if rows else []
            rep["floor"][fl] = _summary(vals) if vals else {"not produced": f"no {fl} floor rows ({set_name})"}
        for arm in ("U", "S"):
            rows = data.rows.get((key, size, arm, set_name))
            vals = _stat_values(rows, metric, cyc) if rows else []
            rep["arms"][arm] = _summary(vals) if vals else {"not produced": f"no {arm} rows ({set_name})"}
        out[h] = rep
    return out


TEST_SETS = ("test", "long_test", "ood")


def _tau_report(data, key) -> dict:
    """The tau_S sensitivity (PREREG 6, R4), on every key: per arm (by size and test set) the minimum entropy
    residual rate over trajectories (min and median of the per-trajectory minima, production per second) and the
    violation counts at tau_S as registered and at the "negative part" reading (violations_S_alt), with the intervals
    counted; and the pilot tau_S with its bootstrap interval over the pilot trajectories (pilot_values.json)."""
    arms = {}
    for (k, size, arm, set_name), seeds in sorted(data.rows.items(), key=lambda x: str(x[0])):
        if k != key or set_name not in TEST_SETS:
            continue
        rows = [r for trajs in seeds.values() for r in trajs.values()]
        mins = [r["entropy_rate_min"] for r in rows if r.get("entropy_rate_min") is not None]
        v_s = [(r.get("violations") or {}).get("S") for r in rows]
        v_alt = [r.get("violations_S_alt") for r in rows]
        n_int = [r.get("violations_intervals", r.get("n_intervals")) for r in rows]
        rep = {"rows": len(rows)}
        rep["entropy_rate_min"] = ({"min": float(min(mins)), "median": float(np.median(mins))} if mins
                                   else "not recorded")
        rep["violations_tau_S"] = int(sum(v_s)) if v_s and None not in v_s else "not recorded"
        rep["violations_tau_S_alt"] = int(sum(v_alt)) if v_alt and None not in v_alt else "not recorded"
        rep["intervals"] = int(sum(n_int)) if n_int and None not in n_int else "not recorded"
        arms[f"{arm} {size} {set_name}"] = rep
    out = {"arms": arms}
    pv = data.files.get("pilot_values.json")
    if pv is None:
        data.miss_file("pilot_values.json")
        out["pilot"] = "not available: no pilot_values.json in the results directory"
    else:
        sens = (pv.get("tau_S_sensitivity") or {}).get(key)
        tau = ((pv.get("thresholds") or {}).get(key) or {}).get("tau_S")
        out["pilot"] = {"tau_S": tau, **(sens or {"not computable": "no tau_S sensitivity in pilot_values.json"})}
    return out


H_FAILED_WORDS = "ran at 4 RK4 steps per snapshot interval: no h of {2, 4} passed the h rule (PREREG 10, R7)"
K_FAILED_WORDS = "C+L does not reproduce C within 1 % (no K of {1, 2, 4, 8} passed; K = 8; PREREG 10, R7)"


def _pilot_outcomes(data) -> dict:
    """The pilot's registered failure outcomes (R7) from pilot_values.json: the keys with no passing h, which ran at 4
    steps per interval, and those with no passing K, where C+L does not reproduce C within 1 %; the file listed in
    missing when absent."""
    pv = data.files.get("pilot_values.json")
    if pv is None:
        data.miss_file("pilot_values.json")
        return {"not available": "no pilot_values.json in the results directory"}
    hf, kf = list(pv.get("h_failed") or []), list(pv.get("K_failed") or [])
    return {"h_failed": hf, "K_failed": kf,
            "statements": [f"{k}: {H_FAILED_WORDS}" for k in hf] + [f"{k}: {K_FAILED_WORDS}" for k in kf]}


def _h5(data, key, draws):
    try:
        seeds, v = data.log_ratio(key, "S", "U", "H5")
    except NotTestable as e:
        return _not_testable(str(e))
    r = _directional(_dir_stats(v, draws), ALPHA, None, None, seeds, "H5", "S", "U")
    r["a_holds"] = r["p"] <= ALPHA
    r["word"] = W.directional_word(r["a_holds"], r["b_holds"], r["ratio"], tuple(r["ci_ratio"]))
    gates = data.files.get("decoder_gate_ood.json")                  # R6 item 8: every 5.1 criterion
    if gates is None or gates.get(key) is None:
        if gates is None:
            data.miss_file("decoder_gate_ood.json")
        r["ood_decoder"] = _not_testable(f"no decoder_gate_ood.json entry for {key}")
        r["interpretable"] = "NOT TESTABLE"
        return r
    g = gates[key] if isinstance(gates[key], list) else [gates[key]]
    ok = all(bool(x["passed"]) for x in g)
    r["ood_decoder"] = {"passed": ok, "gates": g}
    r["interpretable"] = ok
    if not ok:
        r["note"] = "not interpretable as a dynamics result (the OOD decoder error exceeds the 5.1 thresholds)"
    return r


def _h6(data, draws):
    f = data.files.get("h6_regret.json")
    if f is None:
        data.miss_file("h6_regret.json")
        return _not_testable("no h6_regret.json in the results directory")
    reg = {a: {s: list(v) for s, v in seeds_.items()} for a, seeds_ in f["regret"].items()}
    seeds = sorted(set(reg["S"]) & set(reg["U"]), key=int)
    scen = {int(r.get("index", i)): r for i, r in enumerate(f.get("scenarios") or [])}
    no_design = []
    for a in ("S", "U"):                       # review M7: a search with no finite design has regret 1
        for s in seeds:
            for i, x in enumerate(reg[a][s]):
                info = ((scen.get(i) or {}).get("optima") or {}).get(a, {}).get(str(s)) or {}
                if x is None and info.get("no_finite_design"):
                    reg[a][s][i] = 1.0
                    no_design.append({"arm": a, "seed": int(s), "scenario": i})
    nulls = [{"arm": a, "seed": int(s), "scenario": i} for a in ("S", "U") for s in seeds
             for i, x in enumerate(reg[a][s]) if x is None]
    if nulls:                                                        # R6 item 9: never dropped silently
        return _not_testable("regrets not computed (null) for " + ", ".join(
            f"{n['arm']} seed {n['seed']} scenario {n['scenario']}" for n in nulls), null_regrets=nulls)
    v = np.log(np.stack([W.h6_ratio(reg["S"][s], reg["U"][s]) for s in seeds], axis=1))
    st = _dir_stats(v, draws)
    r = _directional(st, ALPHA, st["p"] <= ALPHA, None, [int(s) for s in seeds], "H6", "S", "U")
    r.update(statistic="(r_S + 0.01) / (r_U + 0.01)", set="design scenarios", size="full",
             n_units=int(v.shape[0]), ties=int(st["n_zeros"]),
             expectation="expected INCONCLUSIVE with 8 scenarios (smallest one-sided p 1/256)",
             other_arms={a: reg[a] for a in reg if a not in ("S", "U")}, no_finite_design=no_design)
    r.pop("n_traj", None)
    return r


def _h3b(data, key, n_perm):
    """H3b (R6 item 7): Spearman's rho between U's balance drift at cycle 50 and its eps_50, both
    seed-averaged per trajectory; one-sided permutation p (rho > 0, n_perm permutations, seed 0); 90 %
    percentile interval over n_perm trajectory resamples (seed 0); words.h3b_word."""
    from scipy import stats as sst
    try:
        drift = data.field(key, "U", "full", "long_test", "balance_drift_50", none=math.inf)
        seeds, err, _ = data.matrix(key, "U", "H1")
    except NotTestable as e:
        return _not_testable(str(e) + " (U's long-test rows must carry balance_drift_50)")
    rows = data.rows_of(key, "U", "full", "long_test")
    for s in seeds:                            # review M3: a failed U trajectory gets drift +inf (largest rank)
        n_cyc = len(rows[s][0]["eps"]) if rows[s] else 60
        h1c = H1_CYCLE.get(n_cyc, 50)
        for t, r in enumerate(rows[s]):
            fc = r.get("failed_cycle")
            if not math.isfinite(drift[s][t]) or (fc is not None and int(fc) <= h1c):
                drift[s][t] = math.inf
    d = np.mean([drift[s] for s in seeds], axis=0)
    y = err.mean(axis=1)
    if len(d) != len(y):
        return _not_testable("balance_drift_50 and eps_50 cover different trajectories")
    rho, p = W.h3b_test(d, y, n_perm=n_perm, seed=0)
    rng = np.random.default_rng(0)
    boot = np.empty(n_perm)
    for b in range(n_perm):
        i = rng.integers(0, len(d), len(d))
        boot[b] = sst.spearmanr(d[i], y[i]).statistic
    lo, hi = (float(v) for v in np.nanpercentile(boot, [5, 95]))
    return {"arm": "U", "statistic": "Spearman rho (balance_drift_50, eps_50)", "set": "long_test", "size": "full",
            "rho": float(rho), "p": float(p), "alternative": "greater", "n_perm": int(n_perm), "ci_level": 0.9,
            "ci": [lo, hi], "n_traj": int(len(d)), "seeds": seeds, "word": W.h3b_word(p, rho, (lo, hi)),
            "n_infinite_drift": int(np.sum(np.isinf(d))),
            "description": "an association"}


def _strata(data, key, draws):
    """R-H1 and R-H2 by RH_ads below / at-or-above 1.2 x the step RH (R6 item 13), descriptively: exp(HL)
    with its 90 % pigeonhole interval per stratum."""
    out = {"threshold_factor": STRATUM}
    for h in ("H1", "H2"):
        size = STATS[h][1]
        try:
            rh = data.field(key, "S", size, "long_test", "RH_ads")
            step = data.field(key, "S", size, "long_test", "RH_step")
            seeds, v = data.log_ratio(key, "S", "U", h)
        except NotTestable as e:
            return _not_testable(str(e) + " (the replication's long-test rows must carry RH_ads and RH_step)")
        s0 = min(rh)
        below = np.asarray(rh[s0]) < STRATUM * np.asarray(step[s0])
        res = {}
        for name, mask in (("below", below), ("above", ~below)):
            if mask.sum() < 2:
                res[name] = {"n_traj": int(mask.sum()), "word": "NOT TESTABLE", "reason": "fewer than 2 trajectories"}
                continue
            st = _dir_stats(v[mask], draws)
            lo, hi = _interval(st, ALPHA)
            res[name] = {"n_traj": int(mask.sum()), "ratio": math.exp(st["hl"]),
                         "ci90_ratio": [math.exp(lo), math.exp(hi)], "seeds": seeds}
        out[h] = res
    return out


def _system(data, key, m, m_source, draws, n_perm=H3B_PERM):
    out = {"gates": _gates(data, key), "tests": {}}
    h3a, fixes = _h3a_record(data.files["h3a_gate.json"].get(key), key)
    out["h3a"] = h3a
    out["h3a_fixes"] = fixes
    out["tau_S_sensitivity"] = _tau_report(data, key)            # descriptive, on every key (R4)
    if out["gates"]["failed"]:
        return out
    primary = key == PRIMARY
    demoted = m == "demoted"
    no_margin = m is None
    if no_margin:
        data.miss_file("power.json")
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
        if no_margin:
            raise NotTestable("power.json missing: H4's margin m is unknown")
        if not demoted:
            pvals["H4"] = _tost(x4, math.log(m), ALPHA)["p"]
    except NotTestable as e:
        pre4 = None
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
        try:
            t["H4"] = _h4(data, key, m, demoted, alpha_h=None if demoted else a_h,
                          a_holds=None if demoted else rej, pre=pre4)
            if not demoted:
                t["H4"]["holm_family"] = family
        except NotTestable as e:
            t["H4"] = _not_testable(str(e), arm="S", against="U", statistic=STAT_NAME["H4"])
    t["H4"]["margin_source"] = m_source
    if primary:
        t["H5"] = _h5(data, key, draws)
        t["H6"] = _h6(data, draws)
        t["H3b"] = _h3b(data, key, n_perm)
        for h in ("H1", "H2", "H4", "H5"):          # INCONCLUSIVE is printed with the rule's power (PREREG 6)
            t[h]["power"] = _power(data.files, h, m)
    if key == REPL:
        t["stratified_by_RH"] = _strata(data, key, draws)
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
    if primary:                                   # PREREG 6 descriptive analyses, on A-primary (no words)
        out["sensitivities"] = _sensitivities(data, draws, key)
        out["decoder_only_floor"] = _floor_report(data, key)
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


def _headline(sysres, m, consistency=None, power=None, registered=True):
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
    if row in ("9", "12") and consistency and "H4" in consistency:   # R6 item 16: H4 carries rows 9 and 12
        labels = labels + [f"H4: second isotherm {consistency['H4'][0]}, system B {consistency['H4'][1]}"]
    mm = m if isinstance(m, (int, float)) else M_REGISTERED          # printed only with EQUIVALENT
    sentence = W.compose_headline(row, carrying, h1, h2, labels, cons, sysres["coarse"]["statement"],
                                  h4, mm, qualifiers=registered)     # R6 item 15: R and B rows without qualifiers
    return {"row": row, "carrying": carrying, "sentence": sentence}


def analyse(results_dir: str, draws: int = DRAWS, n_perm: int = H3B_PERM, expected: dict | None = None) -> dict:
    """The confirmatory analysis of every system from the files under results_dir (module docstring).
    draws: bootstrap draws (registered 10,000, R6 item 3); n_perm: H3b's permutations and trajectory
    resamples (registered 10,000, item 7); expected: {(key, size, row arm): seeds}, by default the registered
    design (expected_cells)."""
    if expected is None:                          # the design and the registered descriptive sensitivities
        expected = {**expected_cells(), **expected_sensitivity_cells()}
    data = _Data(load_results(results_dir), expected)
    m, m_source = _margin(data.files)
    systems = {k: _system(data, k, m, m_source, draws, n_perm) for k in KEYS}
    rep = {}
    for h in ("H1", "H2", "H4"):
        p = _word(systems[PRIMARY], h)
        o = {"second isotherm": _word(systems[REPL], h), "system B": _word(systems[SYS_B], h)}
        if h == "H4":
            rep[h] = {k: W.consistency_h4(p, w) for k, w in o.items()}       # R6 item 18
        else:
            rep[h] = {k: W.consistency(p, w) for k, w in o.items()}
    cons = {h: (rep[h]["second isotherm"], rep[h]["system B"]) for h in ("H1", "H2", "H4")}
    power = {h: _power(data.files, h, m) for h in ("H1", "H2", "H4")}
    for k in KEYS:
        systems[k]["headline"] = _headline(systems[k], m, cons if k == PRIMARY else None,
                                           power if k == PRIMARY else None, registered=k == PRIMARY)
        if k != PRIMARY:
            systems[k]["headline"]["registered"] = False
    systems[PRIMARY]["headline"]["registered"] = True
    pilot = _pilot_outcomes(data)
    return {"systems": systems, "replication": rep, "pilot": pilot, "missing": data.missing, "errors": data.errors,
            "h4_margin": m, "h4_margin_source": m_source, "draws": draws, "bootstrap_seed": BOOT_SEED,
            "n_perm": n_perm, "contingency_steps": data.steps, "r6_items": [dict(x) for x in R6_ITEMS],
            "open": list(OPEN)}
