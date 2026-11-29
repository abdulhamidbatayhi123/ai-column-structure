"""The H3a fix ladder as configuration (PREREG 6, H3a; review M1).

PREREG 6 (H3a): "A defect allows only these fixes, in order, each applied to every projected arm (S, S-M, S-Pi, S-L,
U+proj, U+F+proj): 1. halve h; 2. the discrete-gradient integrator; 3. kappa x 10." The fixes accumulate in ladder
order (a record's "fixes" is a prefix of H3A_LADDER) and change, for a projected arm only:

- "halve h": twice the RK4 steps per snapshot interval (h_steps x 2);
- "discrete-gradient integrator": the step of p3b.latent.discrete_gradient instead of RK4 + projection;
- "kappa x 10": the inequality correction's kappa x 10 (S, S-M, S-Pi, S-L; U+proj and U+F+proj have no correction).

S, S-M, S-Pi and S-L (RETRAINED) are trained through their projected step (p3b.train.trainer._window_loss calls
Arm.step), so a fix changes the model being trained: their cells are retrained under it and carry the fixes
(cells.Cell.ladder; job name suffix -x<n>). U+proj and U+F+proj own no parameters (they are U's and U+F's weights
rolled out with S's projection), so they are re-evaluated under the fixes with the same weights.

The fixes of each key come from h3a_gate.json (from_gate): a "pending" record lists the fixes to apply now (written
by p3b.records.derive_h3a when a defect remains and a fix is left), a final record the fixes applied.
"""
from __future__ import annotations

import json
import os

from p3b.records import H3A_LADDER

PROJECTED_ARMS = ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")
RETRAINED = ("S", "S-M", "S-Pi", "S-L")
KAPPA_FACTOR = 10.0


def check(fixes) -> list:
    fixes = list(fixes or ())
    if tuple(fixes) != H3A_LADDER[:len(fixes)]:
        raise ValueError(f"fixes {fixes} are not the H3a ladder {list(H3A_LADDER)} in order")
    return fixes


def config(arm: str, fixes, h_steps: int, kappa: float) -> dict:
    """{"fixes", "h_steps", "integrator", "kappa"} with which `arm` trains and is evaluated under `fixes` (applied to
    projected arms only; every other arm keeps the base values and no fixes)."""
    fixes = check(fixes) if arm in PROJECTED_ARMS else []
    kappa = None if kappa is None else float(kappa)
    h = None if h_steps is None else int(h_steps) * (2 if "halve h" in fixes else 1)   # None: not set (pilot pieces)
    return {"fixes": fixes, "h_steps": h,
            "integrator": "discrete-gradient" if "discrete-gradient integrator" in fixes else "rk4",
            "kappa": kappa * KAPPA_FACTOR if (kappa is not None and "kappa x 10" in fixes) else kappa}


def from_gate(path: str) -> dict:
    """{key: fixes} of every record in h3a_gate.json (a bare "pass": no fix); {} if the file does not exist."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        gate = json.load(f)
    out = {}
    for key, v in gate.items():
        out[key] = check(v.get("fixes", ())) if isinstance(v, dict) else []
    return out
