"""Pre-freeze revision R8 (cs-org2, 2026-12-04): the structured arms' "linalg.svd ... failed to converge".

In pilot r5 (stage 1) and the r8 diagnostic every skipped window of S and S-Pi was a LinAlgError of the projection's
SVD. torch.linalg (2.12.0+cpu, MKL) raises it for a projection matrix with a NaN entry and for no finite matrix tried,
however ill-conditioned: the SVD only reports a state that has already diverged. The projection now names that reason
(NonFiniteProjectionInput, a LinAlgError, so every count and every handler is unchanged) and returns bit-identical
values wherever it returned before (checked against the code at 693887e, copied below)."""
import types

import pytest
import torch

from p3b.latent import integrate as ig
from p3b.latent.arms_structured import structure_terms
from p3b.latent.integrate import _jacobian, balance_project, row_scaled

F64 = torch.float64
N, D = 8, 6


def _typed():
    return getattr(ig, "NonFiniteProjectionInput", None)


def _rand(*s, seed=0):
    return torch.randn(*s, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _ill_conditioned(seed=0):
    """Finite B (N, D, 2) at the edges of conditioning: near-parallel and parallel columns, orthonormal columns (two
    equal singular values), a zero column, columns 1e300 apart in scale, entries near the underflow, |dH|-like ratio."""
    B = _rand(N, D, 2, seed=seed)
    B[0, :, 1] = B[0, :, 0] * (1 + 1e-15)
    B[1, :, 1] = B[1, :, 0]
    B[2] = torch.linalg.qr(_rand(D, 2, seed=seed + 1))[0]
    B[3, :, 1] = 0.0
    B[4, :, 0] *= 1e150
    B[4, :, 1] *= 1e-150
    B[5] *= 1e-300
    B[6, :, 0] *= 5e4
    return B


def _parts(seed=0):
    return (_rand(N, D, seed=seed + 3), _rand(N, D, seed=seed + 4), _rand(N, D, D, seed=seed + 5),
            _rand(N, 2, seed=seed + 6), _rand(N, seed=seed + 7))


# ---- the code before R8 (693887e), verbatim but for the imports ---------------------------------------------------
def _old_structure_terms(B, dS, G, A, targets, phi, kappa, rank_tol=1e-8, metriplectic=True, port_projection=True):
    n, d, m = B.shape
    norms = B.norm(dim=-2, keepdim=True)
    norms = torch.where(norms > 0, norms, torch.ones_like(norms))
    Bs = B / norms
    rank_def = _old_rank_deficient(Bs.transpose(-1, -2), rank_tol)
    Bp = torch.linalg.pinv(Bs, rtol=rank_tol)
    eye = torch.eye(d, dtype=B.dtype).expand(n, d, d)
    P = eye - Bs @ Bp
    g = (P @ dS.unsqueeze(-1)).squeeze(-1)
    g2 = (g * g).sum(-1)
    out = torch.zeros_like(dS)
    if metriplectic:
        Atg = (A.transpose(-1, -2) @ g.unsqueeze(-1))
        out = out + (P @ (A @ Atg)).squeeze(-1)
    deficit = torch.zeros(n, dtype=B.dtype)
    if port_projection:
        BT = Bs.transpose(-1, -2)
        r = targets / norms.squeeze(-2) - (BT @ G.unsqueeze(-1)).squeeze(-1)
        Pi = G + (torch.linalg.pinv(BT, rtol=rank_tol) @ r.unsqueeze(-1)).squeeze(-1)
        delta = phi - (dS * Pi).sum(-1)
        lam = torch.clamp(delta, min=0.0) / (g2 + kappa)
        Pi = Pi + lam.unsqueeze(-1) * g
        deficit = torch.clamp(delta, min=0.0) * kappa / (g2 + kappa)
        out = out + Pi
    else:
        out = out + G
    info = {"rank_deficient": rank_def, "kappa_binds": g2 < 10 * kappa, "residual_deficit": deficit,
            "P_gradS_sq": g2}
    return out, info


def _old_rank_deficient(Js, rank_tol=1e-8):
    with torch.no_grad():
        s = torch.linalg.svdvals(Js)
        return (s > rank_tol * s[..., :1]).sum(-1) < Js.shape[-2]


def _old_balance_project(z, cons, target, iters=20, rank_tol=1e-8, tol=1e-12, scale=None, differentiable=None):
    if differentiable is None:
        differentiable = torch.is_grad_enabled() and (z.requires_grad or target.requires_grad)
    td = target.detach()
    sc = td.abs() if scale is None else td.abs() + scale.detach().to(td.dtype).expand_as(td)
    sc = torch.where(sc > 0, sc, torch.full_like(sc, 1e-300))
    zs = z.detach()
    deficient = torch.zeros(z.shape[0], dtype=torch.bool)
    at_zs = None
    for _ in range(iters):
        c, J = _jacobian(cons, zs)
        todo = ~((c - td).abs() <= tol * sc).all(-1)
        if not bool(todo.any()):
            at_zs = (c, J)
            break
        Js, norms = row_scaled(J)
        deficient |= _old_rank_deficient(Js, rank_tol) & todo
        r = (c - td) / torch.where(norms[..., 0] > 0, norms[..., 0], torch.ones_like(norms[..., 0]))
        step = (torch.linalg.pinv(Js, rtol=rank_tol) @ r.unsqueeze(-1)).squeeze(-1)
        zs = torch.where(todo.unsqueeze(-1), zs - step, zs)
    c, J = at_zs if at_zs is not None else _jacobian(cons, zs)
    rel = ((c - td).abs() / sc)
    info = {"residual": rel.amax(-1), "converged": (rel <= tol).all(-1), "rank_deficient": deficient}
    if not differentiable:
        return zs, info
    Js, norms = row_scaled(J)
    nz = torch.where(norms[..., 0] > 0, norms[..., 0], torch.ones_like(norms[..., 0]))
    Jp = torch.linalg.pinv(Js, rtol=rank_tol)
    dzin = z - z.detach()
    tangent = dzin - (Jp @ (Js @ dzin.unsqueeze(-1))).squeeze(-1)
    z_out = zs - (Jp @ ((c - target) / nz).unsqueeze(-1)).squeeze(-1) + tangent
    return z_out, info


def _same(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


# ---- the evidence: what makes torch.linalg's SVD fail ---------------------------------------------------------------
@pytest.mark.parametrize("shape", [(N, D, 2), (N, 2, D)])
def test_torch_svd_fails_on_a_nan_entry_with_the_pilots_message(shape):
    M = _rand(*shape)
    M[4].view(-1)[3] = float("nan")
    for fn in (torch.linalg.svdvals, lambda A: torch.linalg.pinv(A, rtol=1e-8)):
        with pytest.raises(torch.linalg.LinAlgError, match=r"\(Batch element 4\): The algorithm failed to conve"):
            fn(M)


def test_torch_svd_never_fails_on_finite_ill_conditioned_matrices():
    g = torch.Generator().manual_seed(11)
    for shape in ((D, 2), (2, D), (D, 1), (1, D), (32, 2)):
        for lo, hi in ((-300, 300), (-150, 150), (-30, 30), (-1, 1)):
            E = torch.empty(256, *shape, dtype=F64).uniform_(lo, hi, generator=g)
            sign = torch.randint(0, 2, E.shape, generator=g).to(F64) * 2 - 1
            M = sign * 10.0 ** E
            if shape[-1] == 2:
                M[:128, :, 1] = M[:128, :, 0] * (1 + 1e-14 * torch.randn(128, shape[0], dtype=F64, generator=g))
            torch.linalg.svdvals(M)                         # raises nothing
            torch.linalg.pinv(M, rtol=1e-8)


# ---- R8: the projection names a non-finite input; the counts are unchanged ------------------------------------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("variant", [dict(), dict(metriplectic=False), dict(port_projection=False)])   # S, S-M, S-Pi
def test_a_non_finite_b_is_named_a_diverged_state_for_every_structured_arm(bad, variant):
    B = _ill_conditioned()
    B[4, 2, 0] = bad
    with pytest.raises(torch.linalg.LinAlgError) as e:
        structure_terms(B, *_parts(), kappa=1e-3, **variant)
    T = _typed()
    assert T is not None and isinstance(e.value, T), f"not named: {type(e.value).__name__}: {e.value}"
    assert "structure_terms" in str(e.value) and "batch element(s) [4]" in str(e.value)


def test_a_diverging_gauss_newton_iterate_is_named_a_diverged_state():
    def cons(x):                                         # exp overflows at the sample far from the constraint
        return torch.stack([x.sum(-1), torch.exp(x).sum(-1)], -1)
    z = 0.1 * _rand(N, D)
    z[3, 0] = 750.0
    target = cons(0.1 * _rand(N, D, seed=1))
    with pytest.raises(torch.linalg.LinAlgError) as e:
        balance_project(z, cons, target)
    T = _typed()
    assert T is not None and isinstance(e.value, T), f"not named: {type(e.value).__name__}: {e.value}"
    assert "balance projection" in str(e.value) and "batch element(s) [3]" in str(e.value)
    assert "iteration 0" in str(e.value)                 # the projected step's own input was out of range


def test_a_gauss_newton_overshoot_is_named_with_its_iteration():
    def cons(x):                                         # finite at the start; the first full step overshoots
        return torch.stack([x.sum(-1), torch.exp(10.0 * x).sum(-1)], -1)
    z = 0.1 * _rand(N, D)
    z[5] = -5.0                                          # exp(-50): a nearly flat constraint, a huge Newton step
    target = cons(0.1 * _rand(N, D, seed=1))
    assert bool(torch.isfinite(cons(z)).all())
    with pytest.raises(torch.linalg.LinAlgError) as e:
        balance_project(z, cons, target, backtrack=False)   # the undamped projection (R8 (a') backtracks by default)
    T = _typed()
    assert T is not None and isinstance(e.value, T), f"not named: {type(e.value).__name__}: {e.value}"
    assert "iteration 1" in str(e.value) and "batch element(s) [5]" in str(e.value)


def test_the_named_error_is_a_linalg_error():
    T = _typed()
    assert T is not None and issubclass(T, torch.linalg.LinAlgError)      # every existing handler catches it


def test_the_trainer_counts_why_a_window_was_skipped(monkeypatch):
    from p3b.train import trainer
    T = _typed()
    assert T is not None
    dyn = torch.nn.Linear(2, 2).double()
    outcomes = iter([T("structure_terms: pinv(B): non-finite"), torch.linalg.LinAlgError("finite"), "nan", "ok"])

    def window_loss(*a):
        o = next(outcomes)
        if isinstance(o, Exception):
            raise o
        return torch.tensor(float("nan"), dtype=F64) if o == "nan" else (dyn.weight ** 2).sum()

    monkeypatch.setattr(trainer, "_window_loss", window_loss)
    monkeypatch.setattr(trainer, "windows", lambda ds, n, k, rng: (None,) * 5)
    std = types.SimpleNamespace(encode_features=lambda F: F, encode=lambda X: X)
    h = trainer.train(trainer.Arm("U", dyn, None, std, None), None, trainer.TrainConfig(lr=1e-3, iterations=4, seed=0))
    assert h["skipped"] == 3 and h["skipped_grad"] == 0 and len(h["loss"]) == 4       # PREREG 4's count, as before
    assert h["skip_reasons"] == {"non-finite state": 1, "linalg": 1, "non-finite loss": 1}


# ---- equivalence: where the projection returned before R8, it returns the same bits ---------------------------------
@pytest.mark.parametrize("variant", [dict(), dict(metriplectic=False), dict(port_projection=False)])
def test_structure_terms_unchanged_on_finite_ill_conditioned_inputs(variant):
    for seed in range(3):
        B = _ill_conditioned(seed).requires_grad_(True)
        parts = [p.requires_grad_(True) for p in _parts(seed)]
        new, info_new = structure_terms(B, *parts, kappa=1e-3, **variant)
        g_new = torch.autograd.grad(new.sum(), [B, *parts[:3]], allow_unused=True)
        old, info_old = _old_structure_terms(B, *parts, kappa=1e-3, **variant)
        g_old = torch.autograd.grad(old.sum(), [B, *parts[:3]], allow_unused=True)
        _same(new, old)
        for k in info_old:
            _same(info_new[k], info_old[k])
        for a, b in zip(g_new, g_old):
            assert (a is None) == (b is None)
            if a is not None:
                _same(a, b)


@pytest.mark.parametrize("near_parallel", [False, True])
def test_balance_project_unchanged_where_it_converged(near_parallel):
    w = _rand(D, seed=5).abs() + 0.5

    def cons(x):
        c2 = (x.sum(-1) * (1 + 1e-12)) if near_parallel else (w * torch.exp(0.3 * x)).sum(-1)
        return torch.stack([x.sum(-1) + 0.1 * (x * x).sum(-1), c2], -1)
    target = cons(0.2 * _rand(N, D, seed=6))
    z = (0.2 * _rand(N, D, seed=7)).requires_grad_(True)
    new, info_new = balance_project(z, cons, target)
    g_new = torch.autograd.grad(new.sum(), z)[0]
    old, info_old = _old_balance_project(z, cons, target)
    g_old = torch.autograd.grad(old.sum(), z)[0]
    _same(new, old)
    _same(g_new, g_old)
    for k in info_old:
        _same(info_new[k], info_old[k])
