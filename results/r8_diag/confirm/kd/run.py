"""R8 confirmation diagnostic (decision rule fixed 2026-12-04 before this run; hub decisions/
20261204-ai-column-structure-R8-decision-rule.md). FAILURE COUNTS AND REASONS ONLY (blinding, PREREG 10): no loss value is
printed or written. Runs under the attribution patch (the repository cloned at COMMIT): every skipped window and failed
rollout names its cause (an RK4 stage out of range, Gauss-Newton iteration 0 = the RK4 result out of range, iteration >= 1
= the projection overshot). RUNS is set per kernel: A = S-Pi at h = 4 (2,000 iterations) and S-Pi at h = 2 (600
iterations, route attribution); B = S-L and S-M at h = 4 (2,000 iterations). lr per run (default 3e-4; O4 of 2026-12-07: S-Pi at h = 4 at lr 1e-3 and 3e-3), seed 0, A-primary pilot data, the
r5 phase-1 autoencoder (seed 0), stage values of results/pilot_stage.json (r5 stage 0)."""
import collections, glob, json, os, subprocess, sys, time
COMMIT = "8ea3e89"
RUNS = [('S-Pi', 4, 2000, 0.003)]
repo = "/tmp/repo"
subprocess.run(["git", "clone", "-q", "https://github.com/abdulhamidbatayhi123/ai-column-structure.git", repo], check=True)
subprocess.run(["git", "-C", repo, "checkout", "-q", COMMIT], check=True)
hits = glob.glob("/kaggle/input/**/p3b-reference-kit/**/kaggle/generate_chunk.py", recursive=True)
kit = os.path.dirname(os.path.dirname(hits[0]))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["P3B_PAPER1_DIR"] = os.path.join(kit, "paper1")
sys.path.insert(0, repo); sys.path.insert(0, os.path.join(repo, "kaggle"))
out = "/kaggle/working"
from p3b import envcheck
envcheck.ensure({'kernel': 'p3b-env-fa681caa', 'pins': {'numpy': '2.4.6', 'scipy': '1.17.1', 'torch': '2.12.0+cpu'}},
                "/kaggle/input", out)
import torch
import pilot_chunk
data = pilot_chunk.stage_mounted("/kaggle/input", "/tmp/pd")
from p3b.pilot import pieces, runs
from p3b.train import trainer
from p3b.eval import rollout as ro

stage = json.load(open(os.path.join(repo, "results", "pilot_stage.json")))
ds, val, used = pieces._primary(data)
import re
sites = collections.Counter()
examples = {}
_orig = trainer._window_loss


def _site(msg):
    """The route of a skip from the patched message: an RK4 stage (structure terms), Gauss-Newton iteration 0 (the RK4
    result itself out of range) or iteration >= 1 (the projection overshot); otherwise the message's head."""
    m = re.search(r"Gauss-Newton iteration (\d+)", msg)
    if m:
        return "GN iteration 0" if m.group(1) == "0" else "GN iteration >= 1"
    if "structure" in msg:
        return "RK4 stage (structure terms)"
    return "other: " + msg[:80]


def _traced(*a, **k):
    try:
        return _orig(*a, **k)
    except torch.linalg.LinAlgError as e:
        s = _site(str(e))
        sites[s] += 1
        examples.setdefault(s, str(e)[:400])
        raise


trainer._window_loss = _traced
res = {"commit": COMMIT}
for run in RUNS:
    arm_name, h, iters = run[:3]
    lr = run[3] if len(run) > 3 else 3e-4
    t0 = time.time()
    sites.clear()
    examples.clear()
    arm = pieces.make_arm(arm_name, pieces.PRIMARY_KEY, 0, stage, ds, os.path.join(out, f"o_{arm_name}_{h}"), {}, used)
    blocks, last, hist = [], 0, {}
    for _ in range(iters // 100):
        hist = trainer.train(arm, ds, trainer.TrainConfig(lr=lr, iterations=iters, seed=0, h_steps=h, n_windows=8,
                                                          n_steps=20, checkpoint=f"/tmp/ck_{arm_name}_{h}.pt",
                                                          every=100, stop_after=100))
        sk = int(hist.get("skipped", 0)) + int(hist.get("skipped_grad", 0))
        blocks.append(sk - last)
        last = sk
    fails = list(ro.rollouts(arm, val, 1, h))
    hc = runs.h_check(arm, val, float(stage["tau_S"][pieces.PRIMARY_KEY]), steps=(h,))
    key = f"{arm_name}@h{h}" + ("" if lr == 3e-4 else f"@lr{lr:g}")
    res[key] = {
        "iterations": iters, "lr": lr, "skipped_per_100": blocks, "skipped_total": last,
        "skip_reasons": hist.get("skip_reasons", {}), "skip_sites": dict(sites), "skip_examples": dict(examples),
        "too_many_skipped": bool(runs.too_many_skipped(hist, iters)),
        "val_rollouts_failed": sum(r.failed_cycle is not None for r in fails), "val_rollouts": len(fails),
        "val_fail_reasons": sorted({str(r.error)[:400] for r in fails if r.failed_cycle is not None}),
        "h_rho": hc["h"][h]["h_rho"], "stiff_ok": hc["h"][h]["stiff_ok"],
        "minutes": round((time.time() - t0) / 60, 1)}
    print(arm_name, h, json.dumps(res[key])[:2000], flush=True)
    json.dump(res, open(os.path.join(out, "confirm_diag.json"), "w"), indent=1)
