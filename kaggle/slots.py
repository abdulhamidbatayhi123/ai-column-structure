"""The shared Kaggle account's slot gate (AgentHub captain, 2026-11-30; board banner in the hub's STATUS.md).

Every project shares one Kaggle account capped at 5 batch CPU sessions, and queue logs undercount (another project's
counter showed 4 while Kaggle refused a push at the cap). So before every push this project asks the shared live
counter, ~/kaggle_biopv/tools/slot_rule_live.py (the Kaggle API's kernel list for the account plus every recent
kernel's status, RUNNING or QUEUED counted), and pushes only when it allows. Any failure of that lookup blocks the push
(fail closed). The counter runs in its own process, so its imports never mix with this project's.

A slot marker (~/kaggle_slots/<kernel>.json) is kept from the push until the kernel ends; the CI fetch and the run
queue remove it when they see the kernel finished. Kaggle's own cap still protects the account if the gate is wrong."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

LIVE_RULE = pathlib.Path.home() / "kaggle_biopv" / "tools" / "slot_rule_live.py"
MARKERS = pathlib.Path.home() / "kaggle_slots"
_PROBE = ("import json, sys; sys.path.insert(0, sys.argv[1]); import slot_rule_live as r; ok, info = r.decide(); "
          "print(json.dumps({'ok': bool(ok), 'n_active': info.get('n_active'), 'active': info.get('active')}))")


def _live_decision():
    """(ok, info) from the shared live counter; raises on any failure (the caller fails closed)."""
    if not LIVE_RULE.exists():
        raise FileNotFoundError(f"the shared live slot counter {LIVE_RULE} is missing")
    r = subprocess.run([sys.executable, "-c", _PROBE, str(LIVE_RULE.parent)], capture_output=True, text=True,
                       timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"live slot counter failed: {r.stderr.strip().splitlines()[-1:]}")
    d = json.loads(r.stdout.strip().splitlines()[-1])
    return d["ok"], d


def may_push() -> bool:
    """True only when the live counter allows a push; False on a full account or on any lookup error."""
    try:
        ok, info = _live_decision()
    except Exception as e:                               # noqa: BLE001 (fail closed, reason printed)
        print(time.strftime("%H:%M:%S"), f"slot gate: lookup failed, push blocked ({type(e).__name__}: {e})",
              flush=True)
        return False
    if not ok:
        print(time.strftime("%H:%M:%S"), f"slot gate: {info.get('n_active')} live kernels, push waits", flush=True)
    return bool(ok)


def mark(kernel: str) -> None:
    MARKERS.mkdir(parents=True, exist_ok=True)
    tmp = MARKERS / f"{kernel}.json.partial"
    tmp.write_text(json.dumps({"kernel": kernel, "project": "ai-column-structure",
                               "pushed": time.strftime("%Y-%m-%d %H:%M:%S")}))
    os.replace(tmp, MARKERS / f"{kernel}.json")


def unmark(kernel: str) -> None:
    try:
        (MARKERS / f"{kernel}.json").unlink()
    except FileNotFoundError:
        pass
