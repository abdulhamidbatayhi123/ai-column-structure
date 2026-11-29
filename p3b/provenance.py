"""Provenance: every output file carries the git commit it was produced at."""
import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# The revision of the reference physics (the right-hand sides of p3b.column, p3b.thermal_store and their
# coefficients) that scripts/time_reference.py writes into every timing record. Pre-freeze revision R3 (2026-11-15,
# commits 3e0d614 and 69acea1) changed system A's axial conduction and system B's exchange coefficient; records
# written before the tag existed (the Task 10 kernels at ccb5b67 and d222a54) carry none. scripts/merge_timing.py
# and scripts/check_reference_gate.py refuse any timing record whose tag is not this one. Bump it whenever a
# revision changes what the reference simulators compute, and re-measure the timing.
REFERENCE_PHYSICS = "R3"


def git_commit() -> str:
    """HEAD hash, with "-dirty" if tracked files differ from it.

    Outside a git checkout (the Kaggle kit) it returns "kit:<hash>" from the kit's kit_commit.txt,
    and "unknown" only if neither exists.
    """
    kit = os.path.join(ROOT, "kit_commit.txt")
    if os.path.exists(kit) and not os.path.exists(os.path.join(ROOT, ".git")):
        with open(kit) as f:
            return "kit:" + f.read().strip()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")
