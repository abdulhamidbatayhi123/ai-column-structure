"""The discrete-gradient integrator of the H3a ladder (PREREG 6, H3a fix 2; formulation 5.4: "a discrete-gradient
integrator (exact for all three) is the documented alternative"), on a toy metriplectic system whose functionals are
known in closed form: E (non-quadratic), N (linear) and S, with ports P_E, P_N and Phi_S from the inputs.

The step (p3b.latent.discrete_gradient) is z1 = z0 + h V(z0, z1): S's vector field with every gradient of E^, N^
and S^ replaced by Gonzalez's midpoint discrete gradient and the ports at the midpoint, solved by fixed-point
iteration, then the balance projection. Because the discrete gradient satisfies grad_bar H . (z1 - z0) =
H(z1) - H(z0) exactly, E and N change by exactly h P_E and h P_N, and S by h (P grad_bar S)^T A A^T (P grad_bar S)
+ h grad_bar S . Pi >= h Phi_S, up to the solver tolerance."""
import pytest
import torch

from p3b.latent.arms_structured import SDynamics, SLDynamics
from p3b.latent.discrete_gradient import dg_projected_step, dg_structured_step, gonzalez

torch.set_default_dtype(torch.float64)
C_N = torch.tensor([1.0, 0.5, -0.3, 0.2])


class ToyLF:
    """E = sum z^2/2 + 0.1 z^4, N = c . z, S = sum log(1 + z^2) - 0.05 |z|^2; ports from raw (P_E, P_N, Phi_S)."""
    system = "A"

    def _values(self, z, raw):
        return {"E": (0.5 * z ** 2 + 0.1 * z ** 4).sum(-1), "N": (z * C_N).sum(-1),
                "S": torch.log1p(z ** 2).sum(-1) - 0.05 * (z ** 2).sum(-1),
                "P_E": raw[:, 0], "P_N": raw[:, 1], "Phi_S": raw[:, 2]}

    def evaluate(self, z, raw, grads=True, create_graph=None):
        if create_graph is None:
            create_graph = torch.is_grad_enabled()
        if not grads:
            v = self._values(z, raw)
            return v if create_graph else {k: t.detach() for k, t in v.items()}
        with torch.enable_grad():
            zz = z if z.requires_grad else z.detach().requires_grad_(True)
            v = self._values(zz, raw)
            for n in ("E", "N", "S"):
                v["d" + n] = torch.autograd.grad(v[n].sum(), zz, create_graph=create_graph, retain_graph=True)[0]
        return v if create_graph else {k: t.detach() for k, t in v.items()}


def _random(module, seed=0, std=0.1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return module


def _s(lf, seed=0, std=0.1, **kw):
    """S (or an ablation) with random networks; kappa 1e-10 so the residual deficit of the inequality correction
    (delta kappa / (|P grad S|^2 + kappa), formulation 5.3) is negligible, and the A scaling set to 1."""
    dyn = _random(SDynamics(4, 2, lf, kappa=1e-10, width=16, **kw), seed=seed, std=std)
    dyn.grad_scale.fill_(1.0)
    return dyn


def _setup(n=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 4, generator=g) * 0.8
    feat = torch.randn(n, 2, generator=g)
    return z, feat


def test_gonzalez_discrete_gradient_is_exact_on_the_difference():
    lf = ToyLF()
    g = torch.Generator().manual_seed(3)
    z0, z1 = torch.randn(5, 4, generator=g), torch.randn(5, 4, generator=g)
    raw = torch.zeros(5, 3)
    v0, v1 = lf.evaluate(z0, raw, grads=False), lf.evaluate(z1, raw, grads=False)
    vm = lf.evaluate(0.5 * (z0 + z1), raw)
    for n in ("E", "N", "S"):
        dbar = gonzalez(vm["d" + n], v1[n] - v0[n], z1 - z0)
        assert torch.allclose((dbar * (z1 - z0)).sum(-1), v1[n] - v0[n], rtol=1e-13, atol=1e-13)
    same = gonzalez(vm["dE"], torch.zeros(5), torch.zeros(5, 4))      # dz = 0: the midpoint gradient
    assert torch.equal(same, vm["dE"])


@pytest.mark.parametrize("ports", [(0.0, 0.0, 0.0), (0.3, -0.2, 0.05)])
def test_s_conserves_e_and_n_and_produces_entropy_every_step(ports):
    lf = ToyLF()
    dyn = _s(lf)
    z, feat = _setup()
    raw = torch.tensor(ports).expand(z.shape[0], 3).clone()
    h = torch.full((z.shape[0], 1), 0.05)
    v_start = lf.evaluate(z, raw, grads=False)
    for k in range(40):
        v0 = lf.evaluate(z, raw, grads=False)
        with torch.no_grad():
            z, info = dg_structured_step(dyn, z, feat, raw, h)
        v1 = lf.evaluate(z, raw, grads=False)
        assert bool(info["dg_converged"].all()) and not bool(info["dg_unconverged"].any())
        # entropy: S1 - S0 >= h Phi_S, to the solver tolerance (the residual deficit, kappa = 1e-10, is ~0)
        assert bool(((v1["S"] - v0["S"]) - info["Q_S"] >= -1e-10).all())
        assert torch.allclose(info["Q_E"], h[:, 0] * ports[0]) and torch.allclose(info["Q_S"], h[:, 0] * ports[2])
    n = 40 * 0.05
    assert torch.allclose(v1["E"], v_start["E"] + n * ports[0], rtol=0, atol=1e-10)
    assert torch.allclose(v1["N"], v_start["N"] + n * ports[1], rtol=0, atol=1e-10)


def test_the_balances_hold_without_the_projection_once_converged():
    """The discrete gradient alone carries the balances: the projection afterwards has nothing left to do."""
    lf = ToyLF()
    dyn = _s(lf, seed=5)
    z, feat = _setup(seed=4)
    raw = torch.tensor([0.1, 0.2, 0.0]).expand(z.shape[0], 3).clone()
    h = torch.full((z.shape[0], 1), 0.05)
    with torch.no_grad():
        z1, info = dg_structured_step(dyn, z, feat, raw, h, project=False)
    v0, v1 = lf.evaluate(z, raw, grads=False), lf.evaluate(z1, raw, grads=False)
    assert torch.allclose(v1["E"] - v0["E"], h[:, 0] * 0.1, atol=1e-11)
    assert torch.allclose(v1["N"] - v0["N"], h[:, 0] * 0.2, atol=1e-11)


def test_rk4_with_projection_is_not_entropy_exact_where_dg_is():
    """The point of the fix: on a step large enough for RK4's O(h^5) entropy error to show, the projected RK4 step
    can lose entropy against the port while the discrete-gradient step cannot."""
    from p3b.latent.arms_structured import structured_step
    lf = ToyLF()
    dyn = _s(lf, seed=3, std=0.4)
    z, feat = _setup(n=64, seed=8)
    raw = torch.zeros(z.shape[0], 3)
    h = torch.full((z.shape[0], 1), 0.2)
    with torch.no_grad():
        z_rk, _ = structured_step(dyn, z, feat, raw, h)
        z_dg, info = dg_structured_step(dyn, z, feat, raw, h, iters=200)
    s0 = lf.evaluate(z, raw, grads=False)["S"]
    ok = info["dg_converged"]
    assert bool(ok.any())
    assert bool(((lf.evaluate(z_dg, raw, grads=False)["S"] - s0)[ok] >= -1e-10).all())
    rk_drop = (lf.evaluate(z_rk, raw, grads=False)["S"] - s0).min()
    assert float(rk_drop) < 0.0                              # RK4 + projection loses entropy somewhere


def test_unconverged_solves_are_flagged_as_defects():
    lf = ToyLF()
    dyn = _s(lf, seed=2, std=2.0)
    z, feat = _setup(seed=6)
    raw = torch.zeros(z.shape[0], 3)
    with torch.no_grad():
        _, info = dg_structured_step(dyn, z, feat, raw, torch.full((z.shape[0], 1), 5.0), iters=3)
    assert bool(info["dg_unconverged"].any()) and torch.equal(info["dg_unconverged"], ~info["dg_converged"])


def test_s_l_and_the_ablations_keep_the_balances():
    lf = ToyLF()
    z, feat = _setup(seed=9)
    raw = torch.tensor([0.2, -0.1, 0.0]).expand(z.shape[0], 3).clone()
    h = torch.full((z.shape[0], 1), 0.05)
    for dyn in (_random(SLDynamics(4, 2, lf, kappa=1e-10, width=16, pot_width=8), seed=3),
                _s(lf, seed=3, metriplectic=False), _s(lf, seed=3, port_projection=False)):
        v0 = lf.evaluate(z, raw, grads=False)
        with torch.no_grad():
            z1, info = dg_structured_step(dyn, z, feat, raw, h)
        v1 = lf.evaluate(z1, raw, grads=False)
        assert torch.allclose(v1["E"] - v0["E"], info["Q_E"], atol=1e-10)
        assert torch.allclose(v1["N"] - v0["N"], info["Q_N"], atol=1e-10)


def test_u_proj_takes_the_implicit_midpoint_step_and_the_projection():
    lf = ToyLF()
    net = _random(torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 4)), seed=4)
    z, _ = _setup(seed=10)
    raw = torch.tensor([0.1, 0.0, 0.0]).expand(z.shape[0], 3).clone()
    h = torch.full((z.shape[0], 1), 0.05)
    with torch.no_grad():
        z1, info = dg_projected_step(lambda x: net(x), z, raw, h, lf)
        free, _ = dg_projected_step(lambda x: net(x), z, raw, h, lf, project=False)   # before the projection
        mid = 0.5 * (z + free)
        assert torch.allclose(free, z + h * net(mid), atol=1e-10)
    v0, v1 = lf.evaluate(z, raw, grads=False), lf.evaluate(z1, raw, grads=False)
    assert torch.allclose(v1["E"] - v0["E"], info["Q_E"], atol=1e-10) and bool(info["converged"].all())


def test_the_step_is_differentiable_for_training():
    lf = ToyLF()
    dyn = _s(lf, seed=11)
    z, feat = _setup(seed=12)
    raw = torch.zeros(z.shape[0], 3)
    z1, _ = dg_structured_step(dyn, z, feat, raw, torch.full((z.shape[0], 1), 0.05))
    (z1 ** 2).sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in dyn.parameters())
