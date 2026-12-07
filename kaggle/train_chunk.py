"""Run one study job inside a Kaggle kernel (Plan 4, Task 4): an autoencoder job (--ae NAME), a
cell (--cell NAME), a test-set evaluation (--evaluate CELL SET), a decoder-only floor (--floor AE_JOB SET), H5's
decoder check on the OOD set (--decoder-ood AE_JOB) or the cost of an arm (--cost CELL),
by the names of kaggle/train_jobs.py. Data: the kit's data/study/<system>_<material>
directory (train/ and test/ subdirectories of stored trajectories); pilot values: the kit's
results/pilot_values.json; d and the decoder: the kit's results/decoder_choice.json, from the full-data
decoder gate (--gate-ae jobs, then scripts/decoder_choice.py; PREREG 4 and 5.1), never from the pilot.
Outputs go to --out (the kernel's output directory).

    python kaggle/train_chunk.py --cell p3b-s-a-m303-full-s0 --out OUT [--hours 11] [--resume-from DIR]

A cell still training after --hours checkpoints and writes OUT/RESUME.json; a later kernel given that
output as input continues it with --resume-from.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]
sys.path.insert(0, ROOT)
if os.path.isdir(os.path.join(ROOT, "paper1")):            # inside the kit
    os.environ.setdefault("P3B_PAPER1_DIR", os.path.join(ROOT, "paper1"))

from p3b.pilot.rules import pilot_key  # noqa: E402
from p3b.latent.data import layout  # noqa: E402
from p3b.train.cells import (LEARNED_WITH_AE, SOLVER_ARMS, _train_set, ae_job_name, cells,  # noqa: E402
                             cost_cell, decoder_ood_cell, evaluate_cell, floor_cell, gate_ae, gate_specs, job_name,
                             learned_with_ae, sens_kind, sensitivity_cells, train_cell, train_cell_ae)


def data_dir(c) -> str:
    return os.path.join(ROOT, "data", "study", pilot_key(c.system, c.material))


def decoder_for(c, choice: dict) -> tuple:
    """(decoder, d) of the cell's system and material from decoder_choice.json; the latent-dimension sensitivity's
    cells take the next passing d (d_next; PREREG 6), and stop if there is none."""
    key = pilot_key(c.system, c.material)
    if key not in choice:
        raise KeyError(f"{key} is not in decoder_choice.json: run the full-data decoder gate first")
    v = choice[key]
    if v.get("not_testable"):
        raise RuntimeError(f"{key}: no decoder passes the full-data gate, so it is not testable (PREREG 4)")
    if v.get("needs_conv"):
        raise RuntimeError(f"{key}: no MLP d passed; run the conv gate wave before any cell (PREREG 4)")
    if sens_kind(c.arm) == "d+":
        if v.get("d_next") is None:
            raise RuntimeError(f"{key}: no next passing latent dimension above d = {v['d']}: the latent-dimension "
                               f"sensitivity cannot be produced (PREREG 6)")
        return v["decoder"], int(v["d_next"])
    return v["decoder"], int(v["d"])


def all_cells(choice: dict | None = None) -> list:
    """The study's cells and the descriptive sensitivities' (p3b.train.cells.sensitivity_cells)."""
    return cells() + sensitivity_cells(choice)


def train_ae(c, out: str, choice: dict) -> str:
    """The cell's autoencoder, and beside it <file>.json: the weights' SHA-256 after the first step and every epoch,
    the CPU and numerical settings of the run, the kit commit and torch version (T13; no loss is recorded)."""
    import torch
    from p3b import numerics
    from p3b.latent.data import Standardiser
    from p3b.pilot.pieces import _kit_commit
    from p3b.train.cells import _ae_file, _sha
    ds, _ = _train_set(c, data_dir(c), {})              # degraded for the degraded-data sensitivity
    n_ch, n_out = layout(c.system)
    std = Standardiser.fit(ds.X, ds.n_cells, n_ch, n_out, features=ds.features)
    kind, d = decoder_for(c, choice)
    trace = []
    ae = train_cell_ae(c, ds, std, kind, d, trace=trace)   # plain MSE for the autoencoder-loss sensitivity (R1)
    path = os.path.join(out, _ae_file(c))
    torch.save(ae.state_dict(), path)
    with open(path[:-len(".pt")] + ".json", "w") as f:
        json.dump({"job": ae_job_name(c), "weights": {"file": os.path.basename(path), "sha256": _sha(path)},
                   "params_sha256_trace": trace, "numerics": numerics.cpu_record(), "kit_commit": _kit_commit(),
                   "torch": torch.__version__}, f, indent=1)
    return path


def cell_pilot(c, pilot: dict, choice: dict | None = None, ladder: dict | None = None) -> dict:
    """The pilot values one cell needs (per system and material where PREREG Section 10 says so), with d
    and the decoder from the full-data gate's choice (learned arms only), and the key's H3a fixes from `ladder`
    (p3b.ladder.from_gate of h3a_gate.json; every projected arm is rolled out under them, R7)."""
    key = pilot_key(c.system, c.material)
    th = pilot["thresholds"][key]
    kind, d = decoder_for(c, choice or {}) if c.arm not in SOLVER_ARMS else (None, None)
    tau_alt = ((pilot.get("tau_S_sensitivity") or {}).get(key) or {}).get("tau_S_alt")      # R4's sensitivity
    out = {"lr": pilot["lr"], "iterations": pilot["iterations"], "h_steps": pilot["h_steps"][key],
           "d": d, "decoder": kind, "kappa": th["kappa"], "tau_S": th["tau_S"], "tau_S_alt": tau_alt,
           "K": pilot["K"].get(key),
           "floors": {k[len("violation_"):]: v / 10.0 for k, v in th.items() if k.startswith("violation_")},
           "ladder": list((ladder or {}).get(key, []))}       # the key's H3a fixes (p3b.ladder; U+proj, U+F+proj)
    if sens_kind(c.arm) == "aemse":                         # its decoder gate is scored like the full-data gate
        out["css"] = int(pilot["css"][key])
    if c.arm == "U-long":
        if "iterations_ulong" not in pilot:
            raise KeyError("iterations_ulong (S's measured wall-clock) is required for U-long")
        out["iterations_ulong"] = pilot["iterations_ulong"]
    return out


def _with_ladder(c, p: dict, lad: dict) -> dict:
    """The cell's pilot values with the key's H3a fixes (p3b.ladder.from_gate; U+proj and U+F+proj read them)."""
    return dict(p, ladder=list(lad.get(pilot_key(c.system, c.material), [])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ae")
    g.add_argument("--cell")
    g.add_argument("--evaluate", nargs=2, metavar=("CELL", "SET"))
    g.add_argument("--floor", nargs=2, metavar=("AE_JOB", "SET"),
                   help="the decoder-only floor of one study autoencoder on one test set (PREREG 6, R1)")
    g.add_argument("--decoder-ood", metavar="AE_JOB",
                   help="PREREG 5.1 on the OOD set with one full-data study autoencoder (H5's decoder check, R6 item 8)")
    g.add_argument("--cost", metavar="CELL", help="latency and batched throughput of the cell's arm (R6 item 11)")
    g.add_argument("--gate-ae", help="a full-data decoder-gate autoencoder (kaggle/train_jobs.py gate_jobs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", default=os.path.join(ROOT, "results", "h3a_gate.json"))
    ap.add_argument("--pilot", default=os.path.join(ROOT, "results", "pilot_values.json"))
    ap.add_argument("--decoder-choice", default=os.path.join(ROOT, "results", "decoder_choice.json"))
    ap.add_argument("--resume-from", default=None, help="an earlier session's output (Kaggle kernel input)")
    ap.add_argument("--weights-from", default="/kaggle/input",
                    help="--evaluate: where the training kernel's output (weights, results file) is mounted")
    ap.add_argument("--hours", type=float, default=11.0,
                    help="pause with a checkpoint and RESUME.json after so many hours (Kaggle sessions end at 12)")
    a = ap.parse_args(argv)
    import time
    deadline = time.monotonic() + a.hours * 3600
    os.makedirs(a.out, exist_ok=True)
    with open(a.pilot) as f:
        pilot = json.load(f)
    from p3b.ladder import from_gate
    lad = from_gate(a.gate)                   # the H3a fixes per key (a pending record: those to evaluate under)
    if a.gate_ae:
        spec = next(s for kind in ("mlp", "conv") for s in gate_specs(cells(), kind) if s["name"] == a.gate_ae)
        key = pilot_key(spec["system"], spec["material"])
        c = next(c for c in cells() if (c.system, c.material) == (spec["system"], spec["material"]))
        print(gate_ae(spec, data_dir(c), a.out, css_cycle=int(pilot["css"][key])), flush=True)
        return
    with open(a.decoder_choice) as f:
        choice = json.load(f)
    if a.ae:
        c = next(c for c in all_cells(choice) if learned_with_ae(c) and ae_job_name(c) == a.ae)
        print(train_ae(c, a.out, choice), flush=True)
        return
    if a.floor:
        name, set_name = a.floor
        c = next(c for c in cells() if c.arm in LEARNED_WITH_AE and ae_job_name(c) == name)
        with open(a.gate) as f:
            gate = json.load(f)
        print(floor_cell(c, set_name, data_dir(c), a.out, _with_ladder(c, cell_pilot(c, pilot, choice), lad), gate), flush=True)
        return
    if a.decoder_ood:
        c = next(c for c in cells() if c.arm in LEARNED_WITH_AE and ae_job_name(c) == a.decoder_ood)
        with open(a.gate) as f:
            gate = json.load(f)
        print(decoder_ood_cell(c, data_dir(c), a.out, _with_ladder(c, cell_pilot(c, pilot, choice), lad), gate), flush=True)
        return
    if a.cost:
        c = next(c for c in cells() if job_name(c) == a.cost)
        with open(a.gate) as f:
            gate = json.load(f)
        print(cost_cell(c, data_dir(c), a.out, _with_ladder(c, cell_pilot(c, pilot, choice), lad), gate, weights_from=a.weights_from),
              flush=True)
        return
    if a.evaluate:
        name, set_name = a.evaluate
        c = next(c for c in all_cells(choice) if job_name(c) == name)
        with open(a.gate) as f:
            gate = json.load(f)
        print(evaluate_cell(c, set_name, data_dir(c), a.out, _with_ladder(c, cell_pilot(c, pilot, choice), lad), gate,
                            weights_from=a.weights_from), flush=True)
        return
    c = next(c for c in all_cells(choice) if job_name(c) == a.cell)
    print(train_cell(c, data_dir(c), a.out, _with_ladder(c, cell_pilot(c, pilot, choice), lad), deadline=deadline,
                     resume_from=a.resume_from),
          flush=True)


if __name__ == "__main__":
    main()
