"""Long rollouts of the learned arms (PREREG Sections 2 and 5; Plan 3, Task 4).

A rollout starts from the encoded first stored snapshot of the trajectory and integrates every
snapshot interval with that interval's inputs (piecewise constant), h_steps RK4 steps each
(Arm.step), decoding the state at every snapshot; the last interval of the last cycle is
integrated too, so the release of the last cycle can be closed (X_end). Non-finite states end the
rollout: the remaining snapshots are NaN and the failed cycle (1-based) is recorded; e and epsilon
are then capped by p3b.eval.metrics.apply_failure. The projected arms' defect flags are summed.
Arms C and MUSCL-C are not rolled out here: their stored files (p3b.solvers.coarse.run_c) are read
like the reference.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

# a projection defect (PREREG 5, "rank or kappa binding"; R7: a Gauss-Newton projection that does not converge and
# an unconverged discrete-gradient solve count too). The pilot's defect bound (p3b.pilot.runs.h_check) and H3a
# (p3b.records.derive_h3a) both count the intervals in which any of these is set, through this rollout.
DEFECT_FLAGS = ("rank_deficient", "kappa_binds", "projection_rank_deficient", "projection_unconverged",
                "dg_unconverged")


@dataclass
class RolloutResult:
    X: torch.Tensor                # (cycles, snaps, n_state), unstandardised; NaN after a failure
    X_end: torch.Tensor            # the state at the end of the last cycle
    finite: torch.Tensor           # (cycles,) bool
    failed_cycle: int | None
    cpu_s: float
    flags: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)  # per interval: N, E (balances) and S (entropy)
    error: str | None = None                       # why the rollout stopped, if it did


def phys_scales(ds, js, n_cycles: int):
    """(len(js), T, m) the physical normalisers of the projection's constraints per snapshot interval (the violation
    metric's, p3b.eval.violations.normalisers: energy scale, and feed water for system A, of the interval's cycle),
    the absolute floor of the projection's convergence test (R7, author's decision 5); None where the Dataset has no
    normalisers (a non-finite one counts as 0, i.e. no floor)."""
    from p3b.eval.violations import normalisers
    try:
        norm = normalisers(ds)
    except Exception:                                   # noqa: BLE001 (a Dataset without meta or references)
        return None
    ns = ds.X.shape[2]
    cyc = torch.clamp(torch.arange(n_cycles * ns) // ns, max=norm["energy_scale"].shape[1] - 1)
    cols = [norm["energy_scale"][list(js)][:, cyc]]
    if ds.system == "A":
        cols.append(norm["feed_water"][list(js)][:, cyc])
    out = torch.nan_to_num(torch.stack(cols, -1).to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return out if bool((out > 0).any()) else None


def _takes_scale(arm) -> bool:
    """Whether the arm's step takes the projection's physical scale (p3b.train.trainer.Arm; not an arm wrapped by
    without_floor, nor a step that does not accept it)."""
    import inspect
    if not getattr(arm, "accepts_phys_scale", False):
        return False
    try:
        return "phys_scale" in inspect.signature(arm.step).parameters
    except (TypeError, ValueError):
        return False


class without_floor:
    """An arm rolled out without the projection's absolute floor (the relative test alone, as before R7): the pilot's
    validation losses of phases 1 and 2 keep the values they were collected with."""
    accepts_phys_scale = False

    def __init__(self, arm):
        self._arm = arm

    def __getattr__(self, name):
        return getattr(self._arm, name)


def _step(arm, z, F, R, dt, h_steps, track, sc):
    if sc is not None:
        return arm.step(z, F, R, dt, h_steps, track=track, phys_scale=sc)
    return arm.step(z, F, R, dt, h_steps, track=track)


def _linalg_defect(flags: dict) -> None:
    """A LinAlgError inside the projection: a projection defect in that interval (R7, decision 3), and the rollout
    fails there (all its intervals then count as defect intervals in H3a's pooled rate, p3b.records)."""
    flags["projection_linalg_error"] = flags.get("projection_linalg_error", 0) + 1
    flags["any_defect"] = flags.get("any_defect", 0) + 1


@torch.no_grad()
def rollout(arm, ds, j: int, n_cycles: int, h_steps: int, track: bool = False) -> RolloutResult:
    std = arm.std
    ns, n = ds.X.shape[2], ds.X.shape[-1]
    T = n_cycles * ns
    X0 = ds.X[j, 0, 0]
    F = std.encode_features(ds.features[j, :n_cycles].reshape(T, -1))
    R = ds.raw_inputs[j, :n_cycles].reshape(T, -1)
    t = ds.t[j, :n_cycles].reshape(T)
    dt = torch.empty(T, dtype=t.dtype)
    dt[:-1] = t[1:] - t[:-1]
    dt[-1] = t[-1] - t[-2]                                   # uniform spacing within a half-cycle
    decode = (lambda z: std.decode(z)) if arm.kind == "FNO" else (lambda z: std.decode(arm.ae.decode(z)))
    z = std.encode(X0)[None] if arm.kind == "FNO" else arm.ae.encode(std.encode(X0)[None])
    out = torch.full((T + 1, n), float("nan"), dtype=X0.dtype)
    out[0] = decode(z)[0]
    flags: dict = {}
    residuals: dict = {}
    failed_at, error = None, None
    scs = phys_scales(ds, [j], n_cycles) if _takes_scale(arm) else None
    t0 = time.process_time()
    for i in range(T):
        z_prev = z
        try:                                          # no gradient graphs in evaluation (autograd for the
            z, fl = _step(arm, z, F[i:i + 1], R[i:i + 1], dt[i:i + 1, None], h_steps, track,
                          None if scs is None else scs[:, i])
        except torch.linalg.LinAlgError as exc:       # latent gradients is enabled inside lf)
            failed_at = i + 1                         # a diverged state inside a projection: a failure;
            error = f"{type(exc).__name__}: {exc}"[:200]   # any other error is a bug and propagates
            _linalg_defect(flags)
            break
        z = z.detach()
        if not bool(torch.isfinite(z).all()):
            failed_at = i + 1
            break
        if fl is not None:
            for k, v in fl.items():
                if v.dtype == torch.bool:
                    flags[k] = flags.get(k, 0) + int(v.sum())
            # a defect interval (PREREG 5, "rank or kappa binding"): any defect flag, counted once
            hit = [fl[k] for k in DEFECT_FLAGS if k in fl]
            if hit:
                flags["any_defect"] = flags.get("any_defect", 0) + int(torch.stack([h.any() for h in hit]).any())
            if track and "Q_E" in fl:
                v0 = arm.lf.evaluate(z_prev, R[i:i + 1], grads=False)
                v1 = arm.lf.evaluate(z, R[i:i + 1], grads=False)
                for q in ("N", "E", "S"):
                    if "Q_" + q in fl:
                        residuals.setdefault(q, []).append(float(v1[q] - v0[q] - fl["Q_" + q].detach()))
        x = decode(z)[0]
        if not bool(torch.isfinite(x).all()):
            failed_at = i + 1                                   # snapshot index that failed
            break
        out[i + 1] = x
    cpu = time.process_time() - t0
    X = out[:T].reshape(n_cycles, ns, n)
    finite = torch.isfinite(X).reshape(n_cycles, -1).all(-1)
    if failed_at is not None and failed_at == T:                # only the closing state failed
        finite[-1] = False
    failed_cycle = None if bool(finite.all()) else int(torch.nonzero(~finite)[0]) + 1
    return RolloutResult(X, out[T], finite, failed_cycle, cpu, flags,
                         {k: torch.tensor(v, dtype=torch.float64) for k, v in residuals.items()}, error)


@torch.no_grad()
def rollout_batch(arm, ds, js, n_cycles: int, h_steps: int, track: bool = False) -> list:
    """`rollout` for several trajectories advanced in one tensor (Kaggle: S's step for 48 trajectories
    costs 2.5 x one). Each result equals `rollout(arm, ds, j, ...)` up to rounding: a trajectory whose
    state turns non-finite leaves the batch and the others go on; if a step raises LinAlgError (a
    diverged state inside a projection), that interval is redone one trajectory at a time, so only the
    trajectory that raises fails. cpu_s is the batch's CPU time divided by the number of trajectories."""
    js = list(js)
    B = len(js)
    std = arm.std
    ns, n = ds.X.shape[2], ds.X.shape[-1]
    T = n_cycles * ns
    X0 = ds.X[js, 0, 0]
    F = torch.stack([std.encode_features(ds.features[j, :n_cycles].reshape(T, -1)) for j in js])
    R = ds.raw_inputs[js, :n_cycles].reshape(B, T, -1)
    t = ds.t[js, :n_cycles].reshape(B, T)
    dt = torch.empty(B, T, dtype=t.dtype)
    dt[:, :-1] = t[:, 1:] - t[:, :-1]
    dt[:, -1] = t[:, -1] - t[:, -2]
    decode = (lambda z: std.decode(z)) if arm.kind == "FNO" else (lambda z: std.decode(arm.ae.decode(z)))
    z = std.encode(X0) if arm.kind == "FNO" else arm.ae.encode(std.encode(X0))
    out = torch.full((B, T + 1, n), float("nan"), dtype=X0.dtype)
    out[:, 0] = decode(z)
    flags = [{} for _ in js]
    residuals = [{} for _ in js]
    failed_at, error = [None] * B, [None] * B
    active = list(range(B))
    scs = phys_scales(ds, js, n_cycles) if _takes_scale(arm) else None
    t0 = time.process_time()

    def advance(bs, i):
        idx = torch.tensor(bs)
        zn, fl = _step(arm, z[idx], F[idx, i], R[idx, i], dt[idx, i, None], h_steps, track,
                       None if scs is None else scs[idx, i])
        return [(bs, z[idx], zn.detach(), fl)]

    for i in range(T):
        if not active:
            break
        try:
            groups = advance(active, i)
        except torch.linalg.LinAlgError:
            groups = []
            for b in active:
                try:
                    groups += advance([b], i)
                except torch.linalg.LinAlgError as exc:
                    failed_at[b] = i + 1
                    error[b] = f"{type(exc).__name__}: {exc}"[:200]
                    _linalg_defect(flags[b])
        for bs, z_prev, zn, fl in groups:
            v0 = v1 = None
            if track and fl is not None and "Q_E" in fl:
                raw_i = R[torch.tensor(bs), i]
                v0 = arm.lf.evaluate(z_prev, raw_i, grads=False)
                v1 = arm.lf.evaluate(zn, raw_i, grads=False)
            x_all = decode(zn)
            for r, b in enumerate(bs):
                if not bool(torch.isfinite(zn[r]).all()):
                    failed_at[b] = i + 1
                    continue
                if fl is not None:
                    for k, v in fl.items():
                        if v.dtype == torch.bool:
                            flags[b][k] = flags[b].get(k, 0) + int(v[r])
                    hit = [fl[k][r] for k in DEFECT_FLAGS if k in fl]
                    if hit:
                        flags[b]["any_defect"] = flags[b].get("any_defect", 0) + int(torch.stack(hit).any())
                    if v0 is not None:
                        for q in ("N", "E", "S"):
                            if "Q_" + q in fl:
                                residuals[b].setdefault(q, []).append(
                                    float(v1[q][r] - v0[q][r] - fl["Q_" + q][r].detach()))
                z[b] = zn[r]
                if not bool(torch.isfinite(x_all[r]).all()):
                    failed_at[b] = i + 1
                    continue
                out[b, i + 1] = x_all[r]
        active = [b for b in active if failed_at[b] is None]
    cpu = (time.process_time() - t0) / max(B, 1)
    results = []
    for b in range(B):
        X = out[b, :T].reshape(n_cycles, ns, n)
        finite = torch.isfinite(X).reshape(n_cycles, -1).all(-1)
        if failed_at[b] is not None and failed_at[b] == T:
            finite[-1] = False
        fc = None if bool(finite.all()) else int(torch.nonzero(~finite)[0]) + 1
        results.append(RolloutResult(X, out[b, T], finite, fc, cpu, flags[b],
                                     {k: torch.tensor(v, dtype=torch.float64) for k, v in residuals[b].items()},
                                     error[b]))
    return results


BATCH = 48                      # one test set (PREREG 2) per tensor


def rollouts(arm, ds, n_cycles: int, h_steps: int, track: bool = False, batch: int = BATCH, js=None) -> list:
    """Every trajectory of `ds` (or `js`), rolled out `batch` at a time with `rollout_batch`."""
    js = list(range(ds.X.shape[0])) if js is None else list(js)
    out = []
    for a in range(0, len(js), batch):
        out += rollout_batch(arm, ds, js[a:a + batch], n_cycles, h_steps, track)
    return out
