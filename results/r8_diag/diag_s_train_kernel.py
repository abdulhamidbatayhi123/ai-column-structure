"""Diagnostic (2026-11-30): why S, S-L and S-Pi finished none of their 2,000-iteration learning-rate runs in pilot
phase 1 (r5) although training ran at h = 2. FAILURE COUNTS ONLY (blinding, PREREG 10): skipped iterations per block
of 100 with the reason of each skip (linear-algebra error in the projection, non-finite loss, non-finite gradient),
failed validation rollouts with their reasons, and the stiffness number h rho(J) of the h rule. No loss value is
printed or written. Runs: S at h = 2 and 4, S-Pi at h = 2; learning rate 3e-4 (the smallest of the grid); seed 0;
A-primary pilot data and the r5 phase-1 autoencoder (seed 0)."""
import collections, glob, json, os, sys, time
hits = glob.glob("/kaggle/input/**/p3b-reference-kit/**/kaggle/generate_chunk.py", recursive=True)
kit = os.path.dirname(os.path.dirname(hits[0]))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["P3B_PAPER1_DIR"] = os.path.join(kit, "paper1")
sys.path.insert(0, kit); sys.path.insert(0, os.path.join(kit, "kaggle"))
out = "/kaggle/working"
from p3b import envcheck
envcheck.ensure({'kernel': 'p3b-env-fa681caa', 'pins': {'numpy': '2.4.6', 'scipy': '1.17.1', 'torch': '2.12.0+cpu'}},
                "/kaggle/input", out)
import numpy as np
import torch
import pilot_chunk
data = pilot_chunk.stage_mounted("/kaggle/input", "/tmp/pd")
from p3b.pilot import pieces, runs
from p3b.train import trainer
from p3b.eval import rollout as ro

stage = json.load(open(os.path.join(kit, "results", "pilot_stage.json")))
ds, val, used = pieces._primary(data)
reasons = collections.Counter()
_orig = trainer._window_loss


def _traced(arm, cfg, x0, Fs, R, dt, target, hist, norm, std):
    try:
        loss = _orig(arm, cfg, x0, Fs, R, dt, target, hist, norm, std)
    except torch.linalg.LinAlgError as e:
        reasons["linalg: " + str(e)[:60]] += 1
        raise
    if loss is None:
        reasons["loss None"] += 1
    elif not bool(torch.isfinite(loss)):
        reasons["non-finite loss"] += 1
    return loss


trainer._window_loss = _traced
res = {}
for arm_name, h in (("S", 2), ("S", 4), ("S-Pi", 2)):
    t0 = time.time()
    reasons.clear()
    arm = pieces.make_arm(arm_name, pieces.PRIMARY_KEY, 0, stage, ds, os.path.join(out, f"o_{arm_name}_{h}"), {}, used)
    blocks, last = [], 0
    for stop in range(100, 2001, 100):
        hist = trainer.train(arm, ds, trainer.TrainConfig(lr=3e-4, iterations=2000, seed=0, h_steps=h, n_windows=8,
                                                          n_steps=20, checkpoint=f"/tmp/ck_{arm_name}_{h}.pt",
                                                          every=100, stop_after=100))   # 100 more per call
        sk = int(hist.get("skipped", 0)) + int(hist.get("skipped_grad", 0))
        blocks.append(sk - last)
        last = sk
    fails = list(ro.rollouts(arm, val, 1, h))
    hc = runs.h_check(arm, val, float(stage["tau_S"][pieces.PRIMARY_KEY]), steps=(h,))
    res[f"{arm_name}@h{h}"] = {
        "skipped_per_100": blocks, "skipped_total": last, "skip_reasons": dict(reasons),
        "too_many_skipped": bool(runs.too_many_skipped(hist, 2000)),
        "val_rollouts_failed": sum(r.failed_cycle is not None for r in fails), "val_rollouts": len(fails),
        "val_fail_reasons": sorted({str(r.error)[:80] for r in fails if r.failed_cycle is not None}),
        "h_rho": hc["h"][h]["h_rho"], "stiff_ok": hc["h"][h]["stiff_ok"],
        "minutes": round((time.time() - t0) / 60, 1)}
    print(arm_name, h, json.dumps(res[f"{arm_name}@h{h}"]), flush=True)
    json.dump(res, open(os.path.join(out, "train_diag.json"), "w"), indent=1)
