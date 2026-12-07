"""The blinded pilot rules (PREREG Section 10). Committed and hashed before it is run.

Reads the pilot's results files from one directory and writes results/pilot_values.json with only
the chosen values, this script's SHA-256 and the SHA-256 of every input file. It prints the chosen
values and nothing else: no error value of any arm is ever printed or written (blinding).

Inputs (JSON, written by the pilot runs):
  lr_runs.json            {arm: {lr: validation rollout loss over one cycle after 2,000 iterations}}
  curves.json             {arm: [[iteration, pooled validation loss], ...]}
  h_check.json            {key: {steps per snapshot interval (1, 2, 4): {"viol_rate", "stiff_ok"}}}
  threshold_inputs.json   {key: {"floors", "ref_production", "g2", "defects_per_step", "tau_ref"}}
  wall_per_iter.json      {h: {arm: training seconds per iteration}} (U-long's iteration count, at the chosen h)
  cplusl_K.json           {system_material: {K: epsilon_W of C+L with unit multipliers against C}}
  sds.json                {hypothesis: [[log ratio per seed] per trajectory]}
  css.json                {system_material: [CSS cycle per pilot trajectory]}
  decoder_gate.json       {system_material: {d: gate metrics}} (a risk report: the pilot sets no d,
                          PREREG 10; d is set by the full-data gate, scripts/decoder_choice.py)
  decoder_gate_conv.json  optional, the same for the conv decoder (written when no MLP d passes)
  positive_control.json   {"word": the full rule's word for U full against U quarter}

R7: a key with no passing h runs at 4 steps per interval (listed in "h_failed"), a key with no passing K at K = 8
("K_failed"); unless the positive control's word is SUPPORTED or SMALL the script stops with a non-zero exit and
writes nothing.

    python scripts/pilot_rules.py <pilot_results_dir> [results/pilot_values.json]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p3b.latent.autoencoder import _passed, gate_ratio, pilot_working_decoder  # noqa: E402
from p3b.pilot import rules  # noqa: E402
from p3b.pilot.pieces import PRIMARY_KEY  # noqa: E402

FILES = ("lr_runs.json", "curves.json", "h_check.json", "threshold_inputs.json", "cplusl_K.json",
         "sds.json", "css.json", "decoder_gate.json", "positive_control.json", "wall_per_iter.json")
OPTIONAL = ("decoder_gate_conv.json",        # written only when no MLP d passes (PREREG 4)
            "lr_failures.json")              # R8: the learning-rate and curve runs' failure counts (never a loss)


def _sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(results_dir: str, out_path: str) -> dict:
    data, hashes = {}, {}
    for name in FILES:
        p = os.path.join(results_dir, name)
        with open(p) as f:
            data[name] = json.load(f)
        hashes[name] = _sha(p)
    for name in OPTIONAL:
        p = os.path.join(results_dir, name)
        if os.path.exists(p):
            with open(p) as f:
                data[name] = json.load(f)
            hashes[name] = _sha(p)
    lr, lr_failed = rules.lr_with_fallback({arm: {float(k): v for k, v in by.items()}
                                            for arm, by in data["lr_runs.json"].items()})      # R8: lr_failed listed
    iters = rules.choose_iterations_excluding({arm: [tuple(x) for x in c] for arm, c in data["curves.json"].items()},
                                              lr_failed)
    word = data["positive_control.json"]["word"]
    if word not in rules.POSITIVE_CONTROL_WORDS:   # R7: nothing is chosen; the cause is diagnosed from failure counts
        sys.exit(f"the positive control gave {word!r}, not one of {list(rules.POSITIVE_CONTROL_WORDS)} (U at full "
                 f"iterations "
                 f"against U at a quarter of them, PREREG 10, R7): the pilot stops here; diagnose the cause from "
                 f"failure counts and the rule's code, without any study arm's error, and log the fix as a revision")
    h_steps = {key: rules.choose_h_steps({int(k): v["viol_rate"] for k, v in hs.items()},
                                         {int(k): v["stiff_ok"] for k, v in hs.items()})
               for key, hs in data["h_check.json"].items()}
    h_failed = sorted(key for key, h in h_steps.items() if h is None)      # R7: those keys run at 4, reported
    h_steps = {key: rules.H_FALLBACK if h is None else h for key, h in h_steps.items()}
    th = {key: rules.thresholds(t["floors"], t["ref_production"], t["g2"], t["defects_per_step"], t["tau_ref"], t["tau_floor"])
          for key, t in data["threshold_inputs.json"].items()}
    # U-long on A-primary, at its chosen h (the wall-clock is measured at every h of the grid; R5)
    ulong = (rules.iterations_ulong_at(iters, data["wall_per_iter.json"], h_steps[PRIMARY_KEY])
             if iters is not None and h_steps.get(PRIMARY_KEY) is not None else None)
    K = {key: rules.choose_K({int(k): v for k, v in e.items()}) for key, e in data["cplusl_K.json"].items()}
    K_failed = sorted(key for key, k in K.items() if k is None)            # R7: K = 8, C+L reported as not
    K = {key: rules.K_FALLBACK if k is None else k for key, k in K.items()}   # reproducing C within 1 %
    sds = {}
    for hyp, vals in data["sds.json"].items():
        s_t, s_s = rules.upper80_sd(vals)
        sds[hyp] = {"sd_traj_upper80": s_t, "sd_seed_upper80": s_s}
    css = {key: int(max(c)) for key, c in data["css.json"].items()}
    # PREREG 6, the tau_S sensitivity (R4): the negative-part reading and tau_S's bootstrap interval over the pilot
    # trajectories (the long trajectories the CSS and the reference noise were computed on)
    tau_sens = {key: rules.tau_S_sensitivity(t["ref_production"], t["tau_floor"], len(data["css.json"].get(key, [])))
                for key, t in data["threshold_inputs.json"].items()}
    conv = data.get("decoder_gate_conv.json") or {}
    gate_report = {}                  # a risk report: the pilot does not set d (PREREG 10; d at full data, PREREG 4)
    for key, g in data["decoder_gate.json"].items():
        c = conv.get(key) or {}
        rep = {"passed": {"mlp": {str(k): v for k, v in _passed(g).items()}}}
        if c:
            rep["passed"]["conv"] = {str(k): v for k, v in _passed(c).items()}
        ratios = {kind: {str(k): gate_ratio(v) for k, v in gg.items()}
                  for kind, gg in (("mlp", g), ("conv", c)) if gg and all(isinstance(v, dict) for v in gg.values())}
        if ratios:
            rep["worst_ratio"] = ratios
        rep["working"] = list(pilot_working_decoder(g, c))
        gate_report[key] = rep
    counts = data.get("lr_failures.json") or {}    # R8: an lr_failed arm is reported with its rates' counts and reasons
    lr_failed_counts = {arm: counts[arm] for arm in lr_failed if arm in counts}
    out = {"lr": lr, "lr_failed": lr_failed, "lr_failed_counts": lr_failed_counts, "iterations": iters, "iterations_ulong": ulong, "h_steps": h_steps, "h_failed": h_failed,
           "thresholds": th, "K": K, "K_failed": K_failed, "sds": sds, "css": css, "decoder_gate_pilot": gate_report,
           "positive_control": word, "tau_S_sensitivity": tau_sens,
           "script_sha256": _sha(__file__), "inputs_sha256": hashes}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps({k: out[k] for k in ("lr", "lr_failed", "iterations", "iterations_ulong", "h_steps", "h_failed", "K",
                                          "K_failed", "css", "positive_control")},
                     sort_keys=True))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "pilot_values.json"))
