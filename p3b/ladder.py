"""The H3a fix ladder as configuration (PREREG 6, H3a; review M1; R7, author's decision 4 on the adversarial read).

The ladder is two fixes, applied cumulatively in order to every projected arm (S, S-M, S-Pi, S-L, U+proj, U+F+proj)
AT ROLLOUT ONLY (a record's "fixes" is a prefix of H3A_LADDER):

- "halve h": twice the RK4 steps per snapshot interval (h_steps x 2);
- "discrete-gradient integrator": the step of p3b.latent.discrete_gradient instead of RK4 + projection.

kappa x 10 was dropped (R7): it raises the kappa_binds flag rate and the residual deficit by construction. No arm is
retrained under a fix: every projected arm keeps its trained weights (trained at the base h with RK4), and its
validation, long-validation and then test sets are evaluated with the fix. Cells therefore carry no ladder and keep
their job names; kaggle/train_jobs.ladder_jobs re-evaluates the full-data projected cells' validation sets.

The fixes of each key come from h3a_gate.json (from_gate): a "pending" record lists the fixes to apply now (written
by p3b.records.derive_h3a when a limit is exceeded and a fix is left), a final record the fixes applied.
"""
from __future__ import annotations

import json
import os

from p3b.records import H3A_LADDER

PROJECTED_ARMS = ("S", "S-M", "S-Pi", "S-L", "U+proj", "U+F+proj")


def check(fixes) -> list:
    fixes = list(fixes or ())
    if tuple(fixes) != H3A_LADDER[:len(fixes)]:
        raise ValueError(f"fixes {fixes} are not the H3a ladder {list(H3A_LADDER)} in order")
    return fixes


def config(arm: str, fixes, h_steps: int, kappa: float) -> dict:
    """{"fixes", "h_steps", "integrator", "kappa"} with which `arm` is rolled out under `fixes` (applied to projected
    arms only; every other arm keeps the base values and no fixes). kappa is never changed by a fix; training always
    uses config(arm, [], ...)."""
    fixes = check(fixes) if arm in PROJECTED_ARMS else []
    kappa = None if kappa is None else float(kappa)
    h = None if h_steps is None else int(h_steps) * (2 if "halve h" in fixes else 1)   # None: not set (pilot pieces)
    return {"fixes": fixes, "h_steps": h,
            "integrator": "discrete-gradient" if "discrete-gradient integrator" in fixes else "rk4", "kappa": kappa}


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
