"""The discrete-gradient integrator of the projected latent arms (PREREG 6, H3a fix 2; formulation 5.4: "a
discrete-gradient integrator (exact for all three) is the documented alternative if the count is not negligible").

One step over h with the interval's inputs (piecewise constant, as for RK4) is the implicit relation

    z1 = z0 + h V(z0, z1),

with V the arm's vector field in which every gradient of E^, N^ and S^ is replaced by Gonzalez's midpoint discrete
gradient (O. Gonzalez, J. Nonlinear Sci. 6, 1996)

    grad_bar H(z0, z1) = grad H(zm) + [H(z1) - H(z0) - grad H(zm) . dz] / |dz|^2  dz,   zm = (z0 + z1)/2, dz = z1 - z0,

which satisfies grad_bar H . dz = H(z1) - H(z0) exactly, and the networks and the ports are taken at the midpoint.
For S (formulation 5.3) V = P_bar A A^T P_bar grad_bar S + Pi_bar[G], with P_bar the projector built from B_bar =
[grad_bar E^, grad_bar N^] and Pi_bar the port projection with the discrete gradients and the midpoint ports, so

    E^(z1) - E^(z0) = h P_E(zm),   N^(z1) - N^(z0) = h P_N(zm),
    S^(z1) - S^(z0) = h (P_bar grad_bar S)^T A A^T (P_bar grad_bar S) + h grad_bar S . Pi_bar  >=  h Phi_S(zm),

exactly at the solution of the implicit relation: the balances and the global entropy inequality per step, the
three statements RK4 + projection keeps only for the balances. The residual deficit of the kappa regularisation
(formulation 5.3) remains, as in continuous time. The midpoint port quadratures h P_E(zm), h P_N(zm), h Phi_S(zm)
are the arm's own discrete balance (PREREG 5: "each arm's own stages"); the Gauss-Newton projection onto them
follows (a no-op at a converged solution), so the balances hold to solver tolerance even where the iteration stops
early.

The implicit relation is solved by fixed-point iteration from the explicit Euler predictor, per sample (a converged
sample is frozen, so results do not depend on the batch), at most `iters` times to the relative tolerance `tol`. A
sample that does not converge is flagged ("dg_unconverged"), a defect counted for H3a like rank deficiency or kappa
binding. In training, the iteration runs without a graph and the field is evaluated once more in the graph at the
converged z1 (the gradient through z1's own dependence on the parameters is dropped: a one-step approximation, as
the projection's first-order gradient in p3b.latent.integrate.balance_project).

U+proj and U+F+proj (no metriplectic structure) take the implicit midpoint step z1 = z0 + h f(zm) and the same
projection onto the midpoint balances (dg_projected_step): their entropy is not structured, so only the balances are
exact.
"""
from __future__ import annotations

import torch

from p3b.latent.integrate import RANK_TOL, balance_project

ITERS = 30
TOL = 1e-12
ABS_TOL = 1e-12


def gonzalez(grad_mid, dH, dz, small: float = 1e-12):
    """Gonzalez's midpoint discrete gradient (batch, d) from grad H(zm) (batch, d), H(z1) - H(z0) (batch,) and
    dz = z1 - z0 (batch, d); grad H(zm) where |dz| <= small (1 + |grad H(zm)|-free): the correction is then
    O(|dz|^2) and dominated by rounding."""
    n2 = (dz * dz).sum(-1)
    corr = (dH - (grad_mid * dz).sum(-1)) / torch.where(n2 > small ** 2, n2, torch.ones_like(n2))
    return torch.where((n2 > small ** 2).unsqueeze(-1), grad_mid + corr.unsqueeze(-1) * dz, grad_mid)


def _solve(V, z0, h, iters: int, tol: float):
    """Fixed point of z1 = z0 + h V(z0, z1) per sample; (z1, converged). A sample whose iteration stops contracting
    (or turns non-finite) keeps its best iterate (the smallest update so far) and is reported unconverged.
    Converged: the last update is below tol x the step, or below ABS_TOL (1 + |z0|) (the rounding floor of the
    discrete gradient's difference quotient)."""
    z1 = z0 + h * V(z0, z0)                                      # explicit Euler predictor
    n = z0.shape[0]
    conv = torch.zeros(n, dtype=torch.bool)
    stuck = ~torch.isfinite(z1).all(-1)
    z1 = torch.where(stuck.unsqueeze(-1), z0, z1)
    best = torch.full((n,), float("inf"), dtype=z0.dtype)
    for _ in range(iters):
        z_new = z0 + h * V(z0, z1)
        diff = (z_new - z1).norm(dim=-1)
        finite = torch.isfinite(z_new).all(-1) & torch.isfinite(diff)
        ok = finite & (diff <= tol * (z_new - z0).norm(dim=-1) + ABS_TOL * (1 + z0.norm(dim=-1)))
        grow = ~finite | (diff > 10 * best)                       # diverging: stop this sample at its best iterate
        move = ~conv & ~stuck & ~grow
        z1 = torch.where(move.unsqueeze(-1), z_new, z1)
        best = torch.where(move, diff, best)
        conv = conv | (ok & ~stuck & ~grow)
        stuck = stuck | (grow & ~conv)
        if bool((conv | stuck).all()):
            break
    return z1, conv
def _ports(names, vm, h):
    hh = h[:, 0] if torch.is_tensor(h) and h.dim() == 2 else h
    port = {"E": "P_E", "N": "P_N", "S": "Phi_S"}
    return {q: hh * vm[port[q]] for q in names}


def _project(z_new, lf, raw, v0, Q, rank_tol, scale, project: bool):
    names = ["E", "N"] if lf.system == "A" else ["E"]
    if not project:
        n = z_new.shape[0]
        return z_new, {"rank_deficient": torch.zeros(n, dtype=torch.bool), "converged": torch.ones(n, dtype=torch.bool),
                       "residual": torch.zeros(n, dtype=z_new.dtype)}
    target = torch.stack([v0[q] + Q[q] for q in names], -1)

    def cons(x):
        v = lf.evaluate(x, raw, grads=False)
        return torch.stack([v[q] for q in names], -1)
    return balance_project(z_new, cons, target, rank_tol=rank_tol, scale=scale)


def dg_structured_step(dyn, z, feat, raw, h, rank_tol: float = RANK_TOL, iters: int = ITERS, tol: float = TOL,
                       scale=None, project: bool = True):
    """One discrete-gradient step of S, S-M, S-Pi or S-L (dyn.field_dg); the info of structured_step (defect flags
    of the final field and of the projection, the port quadratures Q_E, Q_N, Q_S, E0, N0, S0) plus dg_converged and
    dg_unconverged."""
    lf = dyn.lf
    v0 = lf.evaluate(z, raw, grads=False)

    def V(a, b):
        return dyn.field_dg(a, b, feat, raw, v0)[0]
    with torch.no_grad():
        z1, conv = _solve(V, z.detach(), h, iters, tol)
    field, info = dyn.field_dg(z, z1.detach(), feat, raw, v0)         # in the graph when training
    z_new = z + h * field
    vm = info.pop("values_mid")
    names = ["E", "N", "S"] if lf.system == "A" else ["E", "S"]
    Q = _ports(names, vm, h)
    z_new, pinfo = _project(z_new, lf, raw, v0, Q, rank_tol, scale, project)
    out = {"rank_deficient": info["rank_deficient"], "kappa_binds": info["kappa_binds"],
           "residual_deficit": info["residual_deficit"].detach(), "projection_rank_deficient": pinfo["rank_deficient"],
           "projection_converged": pinfo["converged"], "projection_residual": pinfo["residual"],
           "dg_converged": conv, "dg_unconverged": ~conv}
    out.update({"Q_" + q: Q[q] for q in names})
    out.update({q + "0": v0[q] for q in ("E", "N", "S") if q in v0})
    return z_new, out


def dg_projected_step(f, z, raw, h, lf, rank_tol: float = RANK_TOL, iters: int = ITERS, tol: float = TOL,
                      scale=None, project: bool = True):
    """U+proj and U+F+proj under the fix: the implicit midpoint step z1 = z0 + h f(zm), then the projection onto the
    midpoint balances; info as projected_rk4_step's (Q_E, Q_N, Q_S, rank_deficient, converged, residual) plus
    dg_converged and dg_unconverged."""
    v0 = lf.evaluate(z, raw, grads=False)

    def V(a, b):
        return f(0.5 * (a + b))
    with torch.no_grad():
        z1, conv = _solve(V, z.detach(), h, iters, tol)
    zm = 0.5 * (z + z1.detach())
    z_new = z + h * f(zm)
    vm = lf.evaluate(zm, raw, grads=False)
    names = ["E", "N", "S"] if lf.system == "A" else ["E", "S"]
    Q = _ports(names, vm, h)
    z_new, pinfo = _project(z_new, lf, raw, v0, Q, rank_tol, scale, project)
    info = {"Q_" + q: Q[q] for q in names}
    info.update(pinfo)
    info.update({"dg_converged": conv, "dg_unconverged": ~conv})
    return z_new, info
