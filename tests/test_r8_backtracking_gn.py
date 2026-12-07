"""R8 (a'), captain addendum A1 of 2026-12-07 (rule 3b of 2026-12-04): the Gauss-Newton balance projection backtracks
for every projected arm. Same tolerance, same 20 iterations; the full step is tried first and kept whenever it lowers
the residual (the largest |cons - target| / (|target| + scale), the "residual" balance_project reports), so the
iterates are identical to the undamped projection wherever its step lowered the residual. Otherwise the step is halved
until it lowers the residual (a non-finite trial never does); a sample whose line search finds no lower residual
keeps its iterate and stops, unconverged, which R7 counts as a projection defect. Route R2 of R8: an undamped iterate
that overshoots into the range where the decoded functionals are not finite."""
import pytest
import torch

from p3b.latent.integrate import NonFiniteProjectionInput, balance_project

D = torch.float64


def _smooth(z):
    """Two mildly curved constraints in 4 dimensions: undamped Gauss-Newton lowers the residual at every step."""
    return torch.stack([z.sum(-1) + 0.05 * (z ** 2).sum(-1), z[..., 0] - z[..., 1] + 0.02 * z[..., 2] ** 3], -1)


def _sqrt(z):
    """sqrt(z0): from z0 = 1 toward 0.1 the undamped step lands at z0 = -0.8, where the constraint is NaN."""
    return torch.sqrt(z[..., :1])


def test_iterates_are_identical_to_the_undamped_projection_where_its_step_lowers_the_residual():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(5, 4, dtype=D, generator=g)
    target = torch.tensor([[0.3, -0.2]], dtype=D).expand(5, 2).clone()
    for iters in (1, 2, 3, 20):
        za, ia = balance_project(z, _smooth, target, iters=iters, backtrack=False)
        zb, ib = balance_project(z, _smooth, target, iters=iters)
        assert torch.equal(za, zb)
        assert torch.equal(ia["residual"], ib["residual"]) and torch.equal(ia["converged"], ib["converged"])


def test_the_undamped_projection_overshoots_into_a_non_finite_state():
    z = torch.ones(1, 1, dtype=D)
    with pytest.raises(NonFiniteProjectionInput, match="Gauss-Newton iteration 1"):
        balance_project(z, _sqrt, torch.full((1, 1), 0.1, dtype=D), backtrack=False)


def test_backtracking_converges_where_the_undamped_step_overshoots():
    z = torch.ones(1, 1, dtype=D)
    zb, info = balance_project(z, _sqrt, torch.full((1, 1), 0.1, dtype=D))
    assert bool(info["converged"].all()) and torch.isfinite(zb).all()
    assert abs(float(zb[0, 0]) - 0.01) < 1e-12


def test_each_sample_backtracks_on_its_own():
    """A sample that needs no backtracking gets exactly the undamped iterate even when another sample backtracks."""
    def cons(z):
        return torch.stack([torch.sqrt(z[..., 0]), z[..., 1]], -1)
    z = torch.tensor([[1.0, 2.0], [0.0225, 1.0]], dtype=D)      # sample 1: sqrt = 0.15 -> 0.1, every full step lowers it
    target = torch.tensor([[0.1, 2.0], [0.1, 1.0]], dtype=D)
    za, _ = balance_project(z[1:], cons, target[1:], backtrack=False)
    zb, info = balance_project(z, cons, target)
    assert torch.equal(zb[1:], za) and bool(info["converged"].all())


def test_a_sample_whose_line_search_finds_no_lower_residual_stops_unconverged():
    """sqrt(z0) toward a negative target: no step lowers |sqrt(z0) + 1| below its value at z0 -> 0, ... the iterate
    keeps the last accepted point, the projection reports it unconverged, and nothing raises."""
    z = torch.full((1, 1), 1e-30, dtype=D)
    zb, info = balance_project(z, _sqrt, torch.full((1, 1), -1.0, dtype=D))
    assert not bool(info["converged"].any()) and torch.isfinite(zb).all() and float(zb[0, 0]) >= 0
