"""T10 constructed cases: system B's two-end outlet (pre-freeze revision R4) for every arm that runs on B.

The arms on B (PREREG Section 0; p3b/train/cells.py DESIGN): U, U+F (and U+F+proj with U+F's weights), S, S-L and C.
P, U+proj, C+L, MUSCL-C and the FNO run on A only; a design guard below records it. Every arm reaches B's outlet
only through the repository functions exercised here:
  * p3b/latent/data.py: layout, outflow_temperature, load_set (the stored `ends`);
  * p3b/latent/physics.py StorePhysics.ports, through LatentFunctionals.evaluate: U's tracked balances, U+F's
    inputs, the projections of U+F+proj, S and S-L, and the port terms of S and S-L;
  * p3b/eval: release, trapezoid_residuals, reference_floor, evaluate (latent arms), evaluate_files (C);
  * p3b/latent/autoencoder.py decoder_gate;
  * p3b/store.py Coarsener (the reference and C store the same way) and p3b/solvers/coarse.py (C).

Cases:
  forward    v > 0: the feed enters at z = 0, so the outlet is T_f(z = L);
  reversed   v < 0: the outlet is T_f(z = 0);
  reversal   at the reversal snapshot the interval that ends there keeps its own direction and the next one takes
             the new one; a reversal strictly INSIDE an interval breaks R4's data assumption (T10 L3): its interval
             is booked with the wrong inputs and end, and nothing in R4 can represent it;
  zero flow  v = 0: no stream, so the ports reduce to the wall terms whichever end is read;
  mirror     the column turned end for end (z -> L - z) with the flow reversed is the same physical system, so every
             port, balance, residual, release, gate value and violation count must be identical.

The learned arms use the identity autoencoder (latent = standardised state) and random networks conjugated by the
mirror, net_m(x) = M net(M x), so whatever asymmetry remains comes from the repository's outlet handling and not
from the networks.
"""
import json
import math

import numpy as np
import pytest
import torch

from p3b.generate import generate_trajectory
from p3b.simulate_b import T_AMB, make_store
from p3b.thermal_store import T0 as T0_B

F64 = torch.float64
PT = dict(T_hot=353.15, T_cold=298.15, v=2.0e-3, alpha=0.7, beta=0.8, index=0, n_cycles=2)
NZ, NC, NS = 32, 8, 20                      # fine cells, stored cells, snapshots per cycle (even: half per half-cycle)
HALF = NS // 2                              # the charge-to-discharge reversal snapshot of every cycle
N_STATE = 2 * NC + 2                        # (T_f, T_s) per cell, then T_f at z = 0 and at z = L (R4)
OUT0, OUTL = 2 * NC, 2 * NC + 1             # the two end channels
PERM = torch.tensor([2 * (NC - 1 - i) + c for i in range(NC) for c in range(2)] + [OUTL, OUT0])
ARMS_ON_B = ("U", "U+F", "U+F+proj", "S", "S-L")       # the learned arms on B; C is tested through its files
V_CASES = (2.0e-3, -2.0e-3, 0.0)                      # forward, reversed, zero flow
SCALE = 2e-3                                          # last-layer weights of the random networks (finite rollouts)


# ---- the mirror --------------------------------------------------------------------------------------------------
def mirror_state(x):
    """B's state on the mirrored column: the cells end for end, the two end temperatures swapped."""
    return x[..., PERM]


def mirror_raw(raw):
    """Raw inputs (v, T_in) on the mirrored column: the velocity reversed, the feed temperature unchanged."""
    out = raw.clone()
    out[..., 0] = -out[..., 0]
    return out


def mirror_features(feat):
    """Features (T_in, T_w, |v|, direction) on the mirrored column, raw or standardised with the direction's
    mean 0 and SD 1 (as in _std below): the direction reversed."""
    out = feat.clone()
    out[..., 3] = -out[..., 3]
    return out


def _mirror_npz(src, dst):
    """The stored trajectory src on the mirrored column, charged from z = L with v < 0: cell arrays end for end, the
    two ends swapped, the direction port and the schedule's velocities negated. The cumulative energy, wall and
    entropy ports and the single outflow temperature are scalars of the same physical process, so unchanged."""
    d = np.load(src, allow_pickle=False)
    arr = {k: d[k] for k in d.files}
    for k in ("channels", "conserved_blocks", "wall_heat_blocks"):          # (cycle, snapshot, cell, ...)
        arr[k] = np.ascontiguousarray(arr[k][:, :, ::-1])
    arr["ends"] = np.ascontiguousarray(arr["ends"][..., ::-1])
    arr["ports_cum"] = arr["ports_cum"].copy()
    arr["ports_cum"][..., 3] *= -1.0
    arr["ports_end"] = arr["ports_end"].copy()
    arr["ports_end"][3] *= -1.0
    meta = json.loads(str(d["meta"]))
    meta["schedule"] = [[ph, dur, [-inp[0]] + list(inp[1:])] for ph, dur, inp in meta["schedule"]]
    meta["mirrored"] = True
    arr["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(dst, **arr)


class IdentityAE(torch.nn.Module):
    """The identity autoencoder on B's state, so a permutation of the latent is the mirror of the column."""

    def encode(self, x):
        return x

    def decode(self, z):
        return z


class MirroredU(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z, feat):
        return mirror_state(self.net(mirror_state(z), mirror_features(feat)))


class MirroredUF(torch.nn.Module):
    """U+F's network on the mirrored column; its scalar terms are mirror-invariant, its gradients mirror."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z, feat, terms):
        t = {k: (mirror_state(v) if k in ("dE", "dS") else v) for k, v in terms.items()}
        return mirror_state(self.net(mirror_state(z), mirror_features(feat), t))


class MirroredG(torch.nn.Module):
    """S's and S-L's G(cat(z, feat))."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        z, f = x[..., :N_STATE], x[..., N_STATE:]
        return mirror_state(self.net(torch.cat([mirror_state(z), mirror_features(f)], -1)))


class MirroredA(torch.nn.Module):
    """A(z) as a flat d x d matrix: M A(M z) M^T."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z):
        A = self.net(mirror_state(z)).reshape(-1, N_STATE, N_STATE)
        return A[:, PERM][:, :, PERM].reshape(A.shape[0], -1)


class MirroredScalar(torch.nn.Module):
    """S-L's learned potentials E_theta, S_theta."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z):
        return self.net(mirror_state(z))


class Spy(torch.nn.Module):
    """U+F's network at a zero increment (as initialised) that records the physical terms it is given."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, z, feat, terms):
        self.seen.append({k: v.detach().clone() for k, v in terms.items()})
        return torch.zeros_like(z)


def _randomise_last(net, scale: float, seed: int):
    last = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        last.weight.copy_(scale * torch.randn(last.weight.shape, generator=g, dtype=F64))
        last.bias.copy_(scale * torch.randn(last.bias.shape, generator=g, dtype=F64))
    return net


def _ports_by_hand(X, raw, phys, end: str = "outflow"):
    """P_E and Phi_S of a decoded B state (1, n_state), written out with the end picked by hand: the outflow end is
    z = L for v > 0 and z = 0 for v < 0 (end="inflow" takes the other one, to show the checks tell them apart)."""
    v, T_in = float(raw[0, 0]), float(raw[0, 1])
    Tf = X[..., :2 * NC].reshape(-1, NC, 2)[..., 0]
    at_L = (v > 0) == (end == "outflow")
    T_out = X[..., OUTL] if at_L else X[..., OUT0]
    wall = phys.h_a * (Tf - T_AMB).sum(-1) * (phys.L / NC)
    stream = abs(v) * phys.rhoc
    return {"E": stream * (T_in - T_out) - wall,
            "S": stream * (math.log(T_in / T0_B) - torch.log(T_out / T0_B)) - wall / T_AMB}


def _rhs(arm, feat, raw):
    """The vector field an arm integrates over one interval (trainer.Arm.step / structured_step)."""
    if arm.kind in ("S", "S-L"):
        return lambda x: arm.dyn(x, feat, raw)[0]
    if arm.kind.startswith("U+F"):
        return lambda x: arm.dyn(x, feat, arm.terms.transform(arm.lf.evaluate(x, raw)))
    return lambda x: arm.dyn(x, feat)


def _same_rows(rows, rows_m):
    assert len(rows) == len(rows_m)
    for a, b in zip(rows, rows_m):
        for key in ("e", "eps", "W_pred", "W_ref", "W_ref_exact", "e_uncapped", "eps_uncapped"):
            np.testing.assert_allclose(b[key], a[key], rtol=1e-7, atol=1e-12, err_msg=key)
        assert b["failed_cycle"] == a["failed_cycle"]
        assert b["violations"] == a["violations"]
        assert b.get("flags") == a.get("flags")
        for q, vals in a.get("residuals_normalised", {}).items():
            np.testing.assert_allclose(b["residuals_normalised"][q], vals, rtol=1e-6,
                                       atol=1e-9 * max(abs(x) for x in vals), err_msg=q)


# ---- fixtures ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("t10_r4")
    ref = d / "b.npz"
    assert generate_trajectory("B", PT, None, N_z=NZ, N_c=NC, path=ref, n_snap=NS).ok
    ref_m = d / "b_mirror.npz"
    _mirror_npz(ref, ref_m)
    return ref, ref_m


@pytest.fixture(scope="module")
def sets(files):
    from p3b.latent.data import load_set
    from p3b.pilot.runs import _physics
    ds, ds_m = load_set([files[0]]), load_set([files[1]])
    return ds, ds_m, _physics(ds)


@pytest.fixture(scope="module")
def c_files(tmp_path_factory):
    from p3b.solvers.coarse import run_c
    d = tmp_path_factory.mktemp("t10_c")
    p = d / "c.npz"
    res = run_c("B", PT, None, N_c=4, path=p, n_snap=NS, n_target=NC)      # C on 4 cells, stored on the 8
    assert res.ok, res.message
    pm = d / "c_mirror.npz"
    _mirror_npz(p, pm)
    return p, pm


@pytest.fixture(scope="module")
def kit(sets):
    from p3b.eval.violations import reference_floor
    from p3b.latent.data import Standardiser
    from p3b.latent.functionals import LatentFunctionals
    from p3b.train.trainer import TermsStandardiser, time_scale
    ds, _, phys = sets
    ae = IdentityAE()
    std = Standardiser(torch.full((N_STATE,), 320.0, dtype=F64), torch.full((N_STATE,), 20.0, dtype=F64),
                       torch.tensor([325.0, T_AMB, 2.0e-3, 0.0], dtype=F64),
                       torch.tensor([30.0, 1.0, 1.0e-3, 1.0], dtype=F64))     # mirror-symmetric by construction
    lf = LatentFunctionals(ae.decode, std, phys, "B", NC)
    X = ds.X.reshape(-1, N_STATE)
    t = lf.evaluate(std.encode(X), ds.raw_inputs.reshape(X.shape[0], -1), grads=True, create_graph=False)
    g = t["dS"] - ((t["dS"] * t["dE"]).sum(-1) / (t["dE"] * t["dE"]).sum(-1))[:, None] * t["dE"]
    kappa = 1e-3 * float(torch.median((g * g).sum(-1)))                       # the pilot's kappa rule
    ch = X[:, :2 * NC].reshape(-1, NC, 2)
    scale = {"E": float(phys.E(ch).abs().max()), "S": float(phys.S(ch).abs().max())}   # round-off of E^, S^
    return dict(ae=ae, std=std, lf=lf, ts=time_scale(ds), kappa=kappa, terms=TermsStandardiser.fit(lf, ae, std, ds),
                floors=reference_floor(ds, phys), tau_S=1e-3, scale=scale)


@pytest.fixture(scope="module")
def arms(kit):
    """Random learned arms and their mirror conjugates, sharing every weight."""
    from p3b.latent.arms_structured import SDynamics, SLDynamics
    from p3b.latent.arms_unstructured import UDynamics, UFDynamics
    from p3b.train.trainer import Arm
    torch.manual_seed(0)
    d, k, ts, kappa, lf = N_STATE, 4, kit["ts"], kit["kappa"], kit["lf"]
    u = UDynamics(d, k, 32, time_scale=ts)
    _randomise_last(u.net, SCALE, 1)
    uf = UFDynamics(d, k, 32, "B", time_scale=ts)
    _randomise_last(uf.net, SCALE, 2)
    s = SDynamics(d, k, lf, kappa, width=32, time_scale=ts)
    _randomise_last(s.G, SCALE, 3)
    sl = SLDynamics(d, k, lf, kappa, width=32, pot_width=16, time_scale=ts)
    _randomise_last(sl.G, SCALE, 4)
    s_m = SDynamics(d, k, lf, kappa, width=32, time_scale=ts)
    s_m.G, s_m.A_net = MirroredG(s.G), MirroredA(s.A_net)
    sl_m = SLDynamics(d, k, lf, kappa, width=32, pot_width=16, time_scale=ts)
    sl_m.G, sl_m.A_net = MirroredG(sl.G), MirroredA(sl.A_net)
    sl_m.E_net, sl_m.S_net = MirroredScalar(sl.E_net), MirroredScalar(sl.S_net)

    def make(kind, dyn):
        return Arm(kind, dyn, kit["ae"], kit["std"], lf, kit["terms"] if kind.startswith("U+F") else None)
    orig = {"U": make("U", u), "U+F": make("U+F", uf), "U+F+proj": make("U+F+proj", uf), "S": make("S", s),
            "S-L": make("S-L", sl)}
    mirr = {"U": make("U", MirroredU(u)), "U+F": make("U+F", MirroredUF(uf)),
            "U+F+proj": make("U+F+proj", MirroredUF(uf)), "S": make("S", s_m), "S-L": make("S-L", sl_m)}
    return orig, mirr


@pytest.fixture(scope="module")
def zero_arms(kit):
    """The arms at a zero learned increment (U, U+F, and S's / S-L's G and A at 0): what remains is the physics,
    so no channel the ports do not read can change a step."""
    from p3b.latent.arms_structured import SDynamics, SLDynamics
    from p3b.latent.arms_unstructured import UDynamics
    from p3b.latent.autoencoder import zero_last
    from p3b.train.trainer import Arm, TermsStandardiser
    d, k, ts, kappa, lf, ae, std = N_STATE, 4, kit["ts"], kit["kappa"], kit["lf"], kit["ae"], kit["std"]
    s0 = SDynamics(d, k, lf, kappa, width=32, time_scale=ts)
    zero_last(s0.A_net)
    sl0 = SLDynamics(d, k, lf, kappa, width=32, pot_width=16, time_scale=ts)
    zero_last(sl0.A_net)
    plain = TermsStandardiser({})              # untransformed, so the recorded U+F inputs are the physical ports
    spy = Spy()
    return {"U": Arm("U", UDynamics(d, k, 32, time_scale=ts), ae, std, lf),
            "U+F": Arm("U+F", spy, ae, std, lf, plain), "U+F+proj": Arm("U+F+proj", spy, ae, std, lf, plain),
            "S": Arm("S", s0, ae, std, lf), "S-L": Arm("S-L", sl0, ae, std, lf)}


# ---- the design ----------------------------------------------------------------------------------------------------
def test_the_arms_run_on_b_are_these_and_the_fno_is_not_one_of_them():
    """U, U+F (U+F+proj evaluated with its weights), S, S-L and C run on B. The FNO does not (T10 I1): its outlet
    head (fno.py:63) predicts both end channels from the mean over the cells, so it tells the ends apart only through
    the grid coordinate. If the FNO or another arm is ever added on B, this guard fails first."""
    from p3b.train.cells import DESIGN, cells
    on_b = {arm for arm, cols in DESIGN if any(c[0] == "B" for c in cols)}
    assert on_b == {"U", "U+F", "S", "S-L", "C"}
    assert {a for c in cells() if c.system == "B" for a in c.evaluate_also} == {"U+F+proj"}


# ---- outflow_temperature (data.py) ---------------------------------------------------------------------------------
@pytest.mark.parametrize("v, end", [(2.0e-3, 1), (-2.0e-3, 0)])
def test_outflow_end_forward_reversed_and_mirrored(v, end):
    from p3b.latent.data import layout, outflow_temperature
    assert layout("B") == (2, 2)
    out = torch.tensor([[300.0, 340.0], [301.0, 351.0]], dtype=F64)             # (T_f at z = 0, T_f at z = L)
    raw = torch.tensor([[v, 330.0], [v, 330.0]], dtype=F64)
    assert torch.equal(outflow_temperature(out, raw), out[:, end])
    assert torch.equal(outflow_temperature(out.flip(-1), mirror_raw(raw)), out[:, end])     # the same fluid leaves


# T10 L4 fixed (data.py: v >= 0 -> z = L, as in the reference); the xfail mark of the patch is removed
def test_zero_flow_outflow_end_follows_the_reference_tie_break():
    from p3b.latent.data import outflow_temperature
    st = make_store(NC)
    f = st.fluxes(st.initial_state(320.0), (0.0, 330.0, T_AMB))
    assert f["g_up"][0] == st.rhoc * (330.0 - T0_B)     # the reference at v = 0: feed at z = 0, outflow at z = L
    out = torch.tensor([300.0, 340.0], dtype=F64)
    assert float(outflow_temperature(out, torch.tensor([0.0, 330.0], dtype=F64))) == 340.0


# ---- StorePhysics.ports and the reference model ----------------------------------------------------------------------
def _profile(st):
    """An asymmetric fluid and solid profile on st's cells (a charge front near z = 0.3 L)."""
    z = (np.arange(st.N) + 0.5) / st.N
    Tf = 298.15 + 55.0 / (1 + np.exp((z - 0.3) / 0.08))
    Ts = Tf - 0.5 * np.sin(np.pi * z) - 0.3 * z
    return Tf, Ts, np.concatenate([st.Cf * (Tf - T0_B), st.Cs * (Ts - T0_B)])


@pytest.mark.parametrize("v", V_CASES)
def test_store_ports_follow_the_reference_budget_and_read_only_the_outflow_end(v):
    from p3b.latent.physics import StorePhysics
    st = make_store(NC)
    ph = StorePhysics(st, T_AMB)
    Tf, Ts, y = _profile(st)
    T_in = 353.15 if v >= 0 else 298.15
    b = st.budget(y, (v, T_in, T_AMB))
    ch = torch.tensor(np.stack([Tf, Ts], -1), dtype=F64)
    out = torch.tensor([Tf[0], Tf[-1]], dtype=F64)
    raw = torch.tensor([v, T_in], dtype=F64)
    P_E, Phi_S = ph.ports(ch, out, raw)
    assert abs(float(P_E) - b["portE"]) <= 1e-12 * abs(b["portE"])
    assert abs(float(Phi_S) - b["portS"]) <= 1e-12 * abs(b["portS"])
    for end in (0, 1):
        bumped = out.clone()
        bumped[end] += 7.0
        dP_E, dPhi_S = (a - c for a, c in zip(ph.ports(ch, bumped, raw), (P_E, Phi_S)))
        if v != 0 and end == (1 if v > 0 else 0):                                 # the outflow end
            assert float(dP_E) == pytest.approx(-abs(v) * st.rhoc * 7.0, rel=1e-9)
        else:                                       # the inflow end, and either end without flow: never read
            assert float(dP_E) == 0.0 and float(dPhi_S) == 0.0
    if v == 0:                                                                     # no stream: the wall alone
        wall = float((ph.h_a * (ch[:, 0] - T_AMB)).sum() * ph.L / NC)
        assert float(P_E) == pytest.approx(-wall, rel=1e-12)
        assert float(Phi_S) == pytest.approx(-wall / T_AMB, rel=1e-12)


@pytest.mark.parametrize("v", V_CASES)
@pytest.mark.parametrize("n", [NC, 4])          # the stored grid, and C's own coarse grid (the same scheme)
def test_mirrored_column_has_mirrored_reference_dynamics_and_identical_ports(v, n):
    from p3b.latent.physics import StorePhysics
    from p3b.simulate_b import _Augmented
    st = make_store(n)
    ph = StorePhysics(st, T_AMB)
    Tf, Ts, y = _profile(st)
    T_in = 353.15 if v >= 0 else 298.15

    def mir(a):                                   # (u_f, u_s) per cell, end for end
        return np.concatenate([a[:n][::-1], a[n:2 * n][::-1]])
    rhs, rhs_m = st.rhs(0.0, y, (v, T_in, T_AMB)), st.rhs(0.0, mir(y), (-v, T_in, T_AMB))
    np.testing.assert_allclose(rhs_m, mir(rhs), rtol=1e-12, atol=1e-12 * np.abs(rhs).max())
    b, b_m = st.budget(y, (v, T_in, T_AMB)), st.budget(mir(y), (-v, T_in, T_AMB))
    for key in ("dE", "portE", "dS", "portS", "sigma"):
        assert b_m[key] == pytest.approx(b[key], rel=1e-12, abs=1e-12 * abs(b["portE"])), key
    aug = _Augmented(st)                                    # the reference's exact port integrands
    ya = np.concatenate([y, np.zeros(n + 4)])
    yam = np.concatenate([mir(y), np.zeros(n + 4)])
    ra, ram = aug.rhs(0.0, ya, (v, T_in, T_AMB)), aug.rhs(0.0, yam, (-v, T_in, T_AMB))
    np.testing.assert_allclose(ram[2 * n:3 * n], ra[2 * n:3 * n][::-1], rtol=1e-14)     # wall heat per cell
    np.testing.assert_allclose(ram[3 * n:], ra[3 * n:], rtol=1e-14)                      # energy, entropy in / out
    ch = torch.tensor(np.stack([Tf, Ts], -1), dtype=F64)
    out = torch.tensor([Tf[0], Tf[-1]], dtype=F64)
    raw = torch.tensor([v, T_in], dtype=F64)
    for p, p_m in zip(ph.ports(ch, out, raw), ph.ports(ch.flip(0), out.flip(0), mirror_raw(raw))):
        assert float(p_m) == pytest.approx(float(p), rel=1e-13)


# ---- what is stored: Coarsener, C's mapping, load_set ----------------------------------------------------------------
def test_coarsener_stores_the_mirrored_column_mirrored_and_the_outlet_by_direction():
    from p3b.store import Coarsener
    st = make_store(NZ)
    _, _, y = _profile(st)
    rng = np.random.default_rng(0)
    Y = np.stack([np.concatenate([y * (1 + 1e-3 * k), rng.random(NZ)]) for k in range(4)])   # + wall heat per cell
    Ym = np.concatenate([Y[:, :NZ][:, ::-1], Y[:, NZ:2 * NZ][:, ::-1], Y[:, 2 * NZ:][:, ::-1]], axis=1)
    ports = np.zeros((4, 6))
    ports[:, 3] = [1, 1, -1, -1]                       # two charging snapshots, two discharging
    ports_m = ports.copy()
    ports_m[:, 3] *= -1
    cz, cz_m = Coarsener("B", NZ, NC, model=st), Coarsener("B", NZ, NC, model=st)
    cz.add_cycle(0, np.arange(4.0), Y, ports)
    cz_m.add_cycle(0, np.arange(4.0), Ym, ports_m)
    np.testing.assert_allclose(cz_m.channels[0], cz.channels[0][:, ::-1], rtol=1e-6)
    np.testing.assert_array_equal(cz_m.ends[0], cz.ends[0][:, ::-1])
    np.testing.assert_array_equal(cz_m.outlet[0], cz.outlet[0])
    np.testing.assert_allclose(cz_m.conserved[0], cz.conserved[0][:, ::-1], rtol=1e-14)
    np.testing.assert_allclose(cz_m.wall[0], cz.wall[0][:, ::-1], rtol=1e-14)
    by_dir = np.where(ports[:, 3] > 0, cz.ends[0][:, 1], cz.ends[0][:, 0]).astype(np.float32)
    np.testing.assert_array_equal(cz.outlet[0][:, 0], by_dir)          # forward: z = L; reversed: z = 0


@pytest.mark.parametrize("mapping", ["minmod", "inject"])
def test_c_mapping_commutes_with_the_mirror_and_keeps_c_own_end_cells(mapping):
    from p3b.solvers.coarse import map_to_target
    n, r = 4, 4
    st = make_store(n)
    _, _, y = _profile(st)
    rng = np.random.default_rng(1)
    Y = np.stack([np.concatenate([y * (1 + 1e-3 * k), rng.random(n)]) for k in range(3)])
    Ym = np.concatenate([Y[:, :n][:, ::-1], Y[:, n:2 * n][:, ::-1], Y[:, 2 * n:][:, ::-1]], axis=1)
    F, Fm = map_to_target(Y, 2, n, r, mapping), map_to_target(Ym, 2, n, r, mapping)
    N = n * r
    np.testing.assert_allclose(Fm, np.concatenate([F[:, :N][:, ::-1], F[:, N:2 * N][:, ::-1], F[:, 2 * N:][:, ::-1]],
                                                  axis=1), rtol=1e-14)
    # the end sub-cells are C's own end cells (no slope there), so the stored ends are C's own outflow cells
    np.testing.assert_array_equal(F[:, 0], Y[:, 0])
    np.testing.assert_array_equal(F[:, N - 1], Y[:, n - 1])


def test_the_mirrored_file_loads_as_the_mirrored_dataset(sets):
    ds, ds_m, _ = sets
    assert torch.equal(ds_m.X, mirror_state(ds.X))
    assert torch.equal(ds_m.raw_inputs, mirror_raw(ds.raw_inputs))
    assert torch.equal(ds_m.features, mirror_features(ds.features))
    for a, b in ((ds_m.E_true, ds.E_true), (ds_m.W_ref, ds.W_ref), (ds_m.wall_abs, ds.wall_abs)):
        assert torch.allclose(a, b, rtol=1e-13, atol=0)


# ---- the evaluation: residuals, floors, release, the decoder gate --------------------------------------------------
def test_residuals_take_each_interval_s_own_outflow_end_including_the_reversal_intervals(sets):
    """trapezoid_residuals (the reference floor; the FNO's and C's balances) against the residual written out with
    the end picked by hand from each interval's own direction, both ends of the interval: z = L over the charge,
    including the interval that ends AT the reversal snapshot, and z = 0 from the reversal snapshot on."""
    from p3b.eval.violations import trapezoid_residuals
    ds, _, phys = sets
    X = ds.X[0].reshape(-1, N_STATE)
    raw = ds.raw_inputs[0].reshape(X.shape[0], -1)
    t = ds.t[0].reshape(-1)
    r = trapezoid_residuals(X, raw, t, phys, "B", NC)
    v, T_in = raw[:-1, 0], raw[:-1, 1]
    assert bool(v[HALF - 1] > 0) and bool(v[HALF] < 0) and bool(v[NS - 1] < 0) and bool(v[NS] > 0)
    end = torch.where(v > 0, OUTL, OUT0)
    i = torch.arange(X.shape[0] - 1)
    T_l, T_r = X[i, end], X[i + 1, end]
    Tf = X[:, :2 * NC].reshape(-1, NC, 2)[..., 0]
    wall = phys.h_a * (Tf - T_AMB).sum(-1) * (phys.L / NC)
    ch = X[:, :2 * NC].reshape(-1, NC, 2)
    dt = t[1:] - t[:-1]
    stream = v.abs() * phys.rhoc
    P_l, P_r = stream * (T_in - T_l) - wall[:-1], stream * (T_in - T_r) - wall[1:]
    want_E = phys.E(ch)[1:] - phys.E(ch)[:-1] - 0.5 * (P_l + P_r) * dt
    S_l = stream * (torch.log(T_in / T0_B) - torch.log(T_l / T0_B)) - wall[:-1] / T_AMB
    S_r = stream * (torch.log(T_in / T0_B) - torch.log(T_r / T0_B)) - wall[1:] / T_AMB
    want_S = phys.S(ch)[1:] - phys.S(ch)[:-1] - 0.5 * (S_l + S_r) * dt
    assert torch.allclose(r["E"], want_E, rtol=1e-9, atol=1e-9 * float(want_E.abs().max()))
    assert torch.allclose(r["S"], want_S, rtol=1e-9, atol=1e-9 * float(want_S.abs().max()))


def test_zero_flow_residuals_read_neither_end(sets):
    from p3b.eval.violations import trapezoid_residuals
    ds, _, phys = sets
    X = ds.X[0, 0, HALF - 1:HALF + 2].clone()             # across the reversal snapshot
    raw = ds.raw_inputs[0, 0, HALF - 1:HALF + 2].clone()
    raw[:, 0] = 0.0
    t = ds.t[0, 0, HALF - 1:HALF + 2]
    r = trapezoid_residuals(X, raw, t, phys, "B", NC)
    Xb = X.clone()
    Xb[:, OUT0] += 5.0
    Xb[:, OUTL] -= 3.0
    rb = trapezoid_residuals(Xb, raw, t, phys, "B", NC)
    assert torch.equal(r["E"], rb["E"]) and torch.equal(r["S"], rb["S"])


def test_mirrored_column_gives_identical_residuals_floors_and_release(sets):
    from p3b.eval.metrics import release
    from p3b.eval.violations import reference_floor, trapezoid_residuals
    ds, ds_m, phys = sets

    def flat(d):
        X = d.X[0].reshape(-1, N_STATE)
        return X, d.raw_inputs[0].reshape(X.shape[0], -1), d.t[0].reshape(-1)
    r, r_m = trapezoid_residuals(*flat(ds), phys, "B", NC), trapezoid_residuals(*flat(ds_m), phys, "B", NC)
    for q in ("E", "S"):
        assert torch.allclose(r_m[q], r[q], rtol=1e-9, atol=1e-9 * float(r[q].abs().max())), q
    f, f_m = reference_floor(ds, phys), reference_floor(ds_m, phys)
    assert f_m.keys() == f.keys()
    for k in f:
        assert f_m[k] == pytest.approx(f[k], rel=1e-6), k
    W = release(ds.X[0][..., -2:], ds.raw_inputs[0], ds.t[0], "B", phys.rhoc)
    W_m = release(ds_m.X[0][..., -2:], ds_m.raw_inputs[0], ds_m.t[0], "B", phys.rhoc)
    assert torch.allclose(W_m, W, rtol=1e-13, atol=0)


def test_release_reads_only_the_discharge_outflow_end_and_is_zero_without_flow(sets):
    from p3b.eval.metrics import release
    ds, _, phys = sets
    out, raw, t = ds.X[0][..., -2:].clone(), ds.raw_inputs[0], ds.t[0]
    W = release(out, raw, t, "B", phys.rhoc)
    assert bool((raw[:, HALF:, 0] < 0).all())            # the discharge flows from z = L: its outflow end is z = 0
    for sl, col in ((slice(None, HALF), slice(None)), (slice(HALF, None), 1)):   # the charge; discharge inflow end
        o = out.clone()
        o[:, sl, col] += 5.0
        assert torch.equal(release(o, raw, t, "B", phys.rhoc), W)
    o = out.clone()
    o[:, HALF:, 0] += 5.0                                 # +5 K at the outflow end over the whole discharge
    t_d = ds.meta[0]["schedule"][1][1]
    want = abs(PT["v"]) * phys.rhoc * 5.0 * t_d
    assert torch.allclose(release(o, raw, t, "B", phys.rhoc) - W, torch.full_like(W, want), rtol=1e-9)
    raw0 = raw.clone()
    raw0[..., 0] = 0.0
    assert torch.equal(release(out, raw0, t, "B", phys.rhoc), torch.zeros_like(W))


def test_decoder_gate_is_identical_on_the_mirrored_column(sets, kit):
    from p3b.latent.autoencoder import decoder_gate
    ds, ds_m, phys = sets
    c = torch.linspace(-0.05, 0.08, N_STATE, dtype=F64)     # a reconstruction error, different on the two ends

    class Shift:
        def __init__(self, c):
            self.c = c

        def encode(self, x):
            return x

        def decode(self, z):
            return z + self.c
    g = decoder_gate(Shift(c), ds, kit["std"], phys)
    g_m = decoder_gate(Shift(c[PERM]), ds_m, kit["std"], phys)
    assert g["outlet_T"] > 0
    for k in ("field_nrmse", "field_nrmse_channels", "outlet_T", "balance_E"):
        assert g_m[k] == pytest.approx(g[k], rel=1e-10), k
    assert g_m["field_nrmse_per_field"] == pytest.approx(g["field_nrmse_per_field"], rel=1e-10)
    assert g_m["passed"] == g["passed"]


# ---- the learned arms ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("v", V_CASES)
@pytest.mark.parametrize("name", ARMS_ON_B)
def test_every_learned_arm_books_the_outflow_end_of_its_interval(name, v, sets, kit, arms, zero_arms):
    """One interval from the reversal snapshot (where a charge interval ends and a discharge one starts) with
    forward, reversed or no flow. The port integrals each arm books on its own RK4 stages (Q_E, Q_S: the violation
    counts; U+F+proj's, S's and S-L's projections) are the stage quadrature of the ports written out by hand with the
    outflow end; U+F's inputs are those ports; the inflow end (either end without flow) changes no step; and the
    mirrored arm on the mirrored column takes the mirrored step and books the same integrals."""
    from p3b.latent.integrate import rk4_step, stage_quadrature
    ds, _, phys = sets
    std = kit["std"]
    T_in = 353.15 if v > 0 else 298.15 if v < 0 else 330.0
    raw = torch.tensor([[v, T_in]], dtype=F64)
    feat = std.encode_features(torch.tensor([[T_in, T_AMB, abs(v), float(np.sign(v))]], dtype=F64))
    h = torch.tensor([[kit["ts"]]], dtype=F64)
    z = std.encode(ds.X[0, 0, HALF])[None]
    arm = zero_arms[name]
    with torch.no_grad():
        if name.startswith("U+F"):
            arm.dyn.seen.clear()
        z1, info = arm.step(z, feat, raw, h, 1, track=True)
        _, stages = rk4_step(_rhs(arm, feat, raw), z, h)
        by_hand = [_ports_by_hand(std.decode(s), raw, phys) for s in stages]
        for q in ("E", "S"):
            want = stage_quadrature([p[q] for p in by_hand], h[:, 0])
            assert torch.allclose(info["Q_" + q], want, rtol=1e-11, atol=0), (q, info["Q_" + q], want)
        if v:                                       # the other end books a very different energy
            wrong = [_ports_by_hand(std.decode(s), raw, phys, end="inflow") for s in stages]
            assert not torch.allclose(stage_quadrature([p["E"] for p in wrong], h[:, 0]), info["Q_E"], rtol=1e-3)
        if name.startswith("U+F"):
            assert torch.allclose(arm.dyn.seen[0]["P_E"], by_hand[0]["E"], rtol=1e-12, atol=0)
            assert torch.allclose(arm.dyn.seen[0]["Phi_S"], by_hand[0]["S"], rtol=1e-12, atol=0)
        bumped = z.clone()
        for c in ([OUT0] if v > 0 else [OUTL] if v < 0 else [OUT0, OUTL]):
            bumped[0, c] += 0.25                                                # + 5 K
        z1b, info_b = arm.step(bumped, feat, raw, h, 1, track=True)
        keep = [i for i in range(N_STATE) if bool(bumped[0, i] == z[0, i])]
        assert torch.allclose(z1b[:, keep], z1[:, keep], rtol=1e-12, atol=0)
        for q in ("Q_E", "Q_S"):
            assert torch.allclose(info_b[q], info[q], rtol=1e-12, atol=0), q
        a, a_m = arms[0][name], arms[1][name]
        z2, i2 = a.step(z, feat, raw, h, 1, track=True)
        z2m, i2m = a_m.step(mirror_state(z), mirror_features(feat), mirror_raw(raw), h, 1, track=True)
        assert torch.allclose(z2m, mirror_state(z2), rtol=1e-10, atol=1e-12)
        for q in ("Q_E", "Q_S"):
            assert torch.allclose(i2m[q], i2[q], rtol=1e-9, atol=0), q


def _paired_rollouts(a, a_m, ds, ds_m, std):
    """The arm rolled out over the two cycles exactly as eval.rollout does, and at every interval the mirrored arm
    stepped from the mirror of the arm's state with the mirrored inputs (teacher forcing: S's and S-L's vector fields
    switch (max(0, delta), kappa binding) and amplify round-off, so two free mirrored rollouts drift apart even when
    every single step is conjugate to round-off). Returns both RolloutResults, the per-step bookkeeping of both, and
    the largest one-step deviation in the latent."""
    from p3b.eval.rollout import DEFECT_FLAGS, RolloutResult
    T = 2 * NS
    F, Fm = (std.encode_features(d.features[0, :2].reshape(T, -1)) for d in (ds, ds_m))
    R, Rm = (d.raw_inputs[0, :2].reshape(T, -1) for d in (ds, ds_m))
    t = ds.t[0, :2].reshape(T)
    dt = torch.empty(T, dtype=F64)
    dt[:-1] = t[1:] - t[:-1]
    dt[-1] = t[-1] - t[-2]
    z = a.ae.encode(std.encode(ds.X[0, 0, 0])[None])
    sides = [dict(out=[std.decode(a.ae.decode(z))[0]], flags={}, res={"E": [], "S": []}, steps=[]) for _ in range(2)]
    sides[1]["out"] = [std.decode(a_m.ae.decode(mirror_state(z)))[0]]
    dev = 0.0
    with torch.no_grad():
        for i in range(T):
            zn, fl = a.step(z, F[i:i + 1], R[i:i + 1], dt[i:i + 1, None], 1, track=True)
            zm, flm = a_m.step(mirror_state(z), Fm[i:i + 1], Rm[i:i + 1], dt[i:i + 1, None], 1, track=True)
            dev = max(dev, float((zm - mirror_state(zn)).abs().max()))
            for side, arm, f, z0, z1, raw in ((sides[0], a, fl, z, zn, R[i:i + 1]),
                                              (sides[1], a_m, flm, mirror_state(z), zm, Rm[i:i + 1])):
                for k, v in f.items():
                    if v.dtype == torch.bool:
                        side["flags"][k] = side["flags"].get(k, 0) + int(v.sum())
                hit = [f[k] for k in DEFECT_FLAGS if k in f]
                if hit:
                    side["flags"]["any_defect"] = side["flags"].get("any_defect", 0) + \
                        int(torch.stack([h.any() for h in hit]).any())
                v0, v1 = arm.lf.evaluate(z0, raw, grads=False), arm.lf.evaluate(z1, raw, grads=False)
                for q in ("E", "S"):
                    side["res"][q].append(float(v1[q] - v0[q] - f["Q_" + q].detach()))
                side["steps"].append({k: v.detach().clone() for k, v in f.items()})
                side["out"].append(std.decode(arm.ae.decode(z1))[0])
            z = zn.detach()
    results = []
    for side in sides:
        out = torch.stack(side["out"])
        X = out[:T].reshape(2, NS, -1)
        results.append(RolloutResult(X, out[T], torch.isfinite(X).reshape(2, -1).all(-1), None, 0.0, side["flags"],
                                     {q: torch.tensor(v, dtype=F64) for q, v in side["res"].items()}))
    return results[0], results[1], sides[0]["steps"], sides[1]["steps"], dev


@pytest.mark.parametrize("name", ARMS_ON_B)
def test_every_learned_arm_steps_every_interval_of_two_cycles_mirrored(name, sets, kit, arms):
    """All 40 intervals of two cycles (four flow reversals): from the mirror of the arm's own state, the mirrored arm
    takes the mirrored step, books the same port integrals and raises the same defect flags, to round-off. The paired
    roll-out reproduces eval.rollout exactly."""
    from p3b.eval import rollout as ro
    ds, ds_m, phys = sets
    a, a_m = arms[0][name], arms[1][name]
    r, r_m, steps, steps_m, dev = _paired_rollouts(a, a_m, ds, ds_m, kit["std"])
    study = ro.rollout(a, ds, 0, 2, 1, track=True)                 # the paired roll-out is the study's roll-out
    assert torch.equal(study.X, r.X) and torch.equal(study.X_end, r.X_end) and study.flags == r.flags
    assert all(torch.equal(study.residuals[q], r.residuals[q]) for q in ("E", "S"))
    assert dev < 1e-10, dev                                         # standardised latent: 2e-9 K
    for i, (s, s_m) in enumerate(zip(steps, steps_m)):
        for q in ("Q_E", "Q_S"):
            assert torch.allclose(s_m[q], s[q], rtol=1e-9, atol=1e-12 * kit["scale"][q[-1]]), (i, q)
        for k, v in s.items():
            if v.dtype == torch.bool:
                assert torch.equal(s_m[k], v), (i, k)
    assert r_m.flags == r.flags


@pytest.mark.parametrize("name", ARMS_ON_B)
def test_mirrored_column_gives_the_same_evaluation_for_every_learned_arm(name, sets, kit, arms):
    """The study's evaluation (e, epsilon on the arm's own outlet channels, failure, violation counts, defect flags)
    of the arm's two cycles and of the mirrored arm's on the mirrored column."""
    from p3b.eval.evaluate import evaluate
    ds, ds_m, phys = sets
    a, a_m = arms[0][name], arms[1][name]
    r, r_m, _, _, _ = _paired_rollouts(a, a_m, ds, ds_m, kit["std"])
    for q, x in r.residuals.items():
        assert torch.allclose(r_m.residuals[q], x, rtol=1e-8, atol=1e-11 * kit["scale"][q]), q
    rows = evaluate(a, ds, phys, 2, 1, kit["floors"], kit["tau_S"], 0, results=[r])
    rows_m = evaluate(a_m, ds_m, phys, 2, 1, kit["floors"], kit["tau_S"], 0, results=[r_m])
    _same_rows(rows, rows_m)


@pytest.mark.parametrize("name", ("U", "U+F", "U+F+proj"))
def test_free_mirrored_rollouts_agree_for_the_arms_without_switches(name, sets, kit, arms):
    """U, U+F and U+F+proj have smooth vector fields, so the two free (batched, as evaluate runs them) roll-outs stay
    together to round-off. S and S-L are covered interval by interval above: their switching vector fields amplify
    round-off between two free roll-outs (measured with these random weights: from 1e-16 to 26.6 K for S and 0.64 K
    for S-L in 40 intervals; 5e-2 K and 3e-3 K with G = 0), while every single step stays conjugate to <= 4e-13."""
    from p3b.eval import rollout as ro
    ds, ds_m, _ = sets
    a, a_m = arms[0][name], arms[1][name]
    r, r_m = ro.rollouts(a, ds, 2, 1, track=True)[0], ro.rollouts(a_m, ds_m, 2, 1, track=True)[0]
    assert r.failed_cycle is None and r_m.failed_cycle is None, (r.error, r_m.error)
    assert torch.allclose(r_m.X, mirror_state(r.X), rtol=1e-12, atol=1e-9)
    assert torch.allclose(r_m.X_end, mirror_state(r.X_end), rtol=1e-12, atol=1e-9)
    for q, x in r.residuals.items():
        assert torch.allclose(r_m.residuals[q], x, rtol=1e-8, atol=1e-11 * kit["scale"][q]), q
    assert r_m.flags == r.flags


# ---- arm C ---------------------------------------------------------------------------------------------------------
def test_c_files_store_c_own_end_cells_and_score_identically_on_the_mirrored_column(sets, kit, c_files):
    from p3b.eval.evaluate import evaluate_files
    from p3b.latent.data import load_set, outflow_temperature
    ds, ds_m, phys = sets
    d = np.load(c_files[0])
    np.testing.assert_allclose(d["ends"][..., 0], d["channels"][..., 0, 0], rtol=1e-6)     # C's first cell
    np.testing.assert_allclose(d["ends"][..., 1], d["channels"][..., -1, 0], rtol=1e-6)    # C's last cell
    cs = load_set([c_files[0]])
    np.testing.assert_allclose(outflow_temperature(cs.X[0][..., -2:], cs.raw_inputs[0]).numpy(), d["outlet"][..., 0],
                               rtol=1e-6)                       # the stored outlet is the end of each direction
    rows = evaluate_files({"C": [c_files[0]]}, ds, phys, 2, 0, floors=kit["floors"], tau_S=kit["tau_S"])
    rows_m = evaluate_files({"C": [c_files[1]]}, ds_m, phys, 2, 0, floors=kit["floors"], tau_S=kit["tau_S"])
    assert rows[0]["violations_intervals"] == rows_m[0]["violations_intervals"] == 2 * NS - 1
    _same_rows(rows, rows_m)


# ---- a reversal inside an interval (T10 L3) --------------------------------------------------------------------------
def test_a_reversal_inside_an_interval_wrecks_its_residual_and_the_direction_port_cannot_tell(files, sets):
    """Keep every other snapshot of each half-cycle, so that the charge-to-discharge reversal falls on a kept
    snapshot (ALIGNED), or keep the discharge's odd snapshots, so that it falls 0.71 of the way into an interval
    (INSIDE). Both files have the same interval inputs (data._inputs) and stored direction port at every kept
    snapshot, so a direction-port check passes both; only the snapshot times show the second. Its reversal
    interval is booked as charge throughout, and its energy residual dwarfs every other interval's."""
    from p3b.eval.violations import trapezoid_residuals
    from p3b.latent.data import _inputs
    _, _, phys = sets
    d = np.load(files[0], allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    aligned = list(range(0, HALF, 2)) + list(range(HALF, NS, 2))
    inside = list(range(0, HALF, 2)) + list(range(HALF + 1, NS, 2))
    ratio = {}
    for name, idx in (("aligned", aligned), ("inside", inside)):
        ch, ends = d["channels"][:, idx].astype(float), d["ends"][:, idx]
        nc, ns = ch.shape[:2]
        X = torch.tensor(np.concatenate([ch.reshape(nc, ns, -1), ends], -1), dtype=F64).reshape(nc * ns, -1)
        raw = torch.tensor(np.ascontiguousarray(_inputs(meta, nc, ns)[0]), dtype=F64).reshape(nc * ns, -1)
        assert np.array_equal(np.sign(raw[:, 0].numpy()), d["ports_cum"][:, idx, 3].reshape(-1))
        t = torch.tensor(d["t"][:, idx], dtype=F64).reshape(-1)
        rate = (trapezoid_residuals(X, raw, t, phys, "B", NC)["E"] / (t[1:] - t[:-1])).abs().numpy()
        at_rev = (np.arange(len(rate)) % ns) == ns // 2 - 1          # the interval ending at / straddling it
        ratio[name] = rate[at_rev].max() / rate[~at_rev].max()
    assert ratio["aligned"] < 3.0, ratio
    assert ratio["inside"] > 30.0, ratio
