"""kaggle/ci.py run as a script (sys.path[0] = kaggle/) must load the repository's slot gate, not the pip `kaggle`
package (the R8 CI launch of 2026-12-06 died on `from kaggle import slots` resolving to site-packages)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_ci_script_loads_repository_slot_gate():
    code = ("import runpy, sys; sys.argv=['ci.py']; sys.path.insert(0, %r); "
            "import types; sys.modules['kaggle'] = types.ModuleType('kaggle'); "   # the pip package already imported
            "g = runpy.run_path(%r, run_name='ci_mod'); m = g['_slots'](); "
            "print(m.__file__)") % (os.path.join(ROOT, "kaggle"), os.path.join(ROOT, "kaggle", "ci.py"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.path.dirname(ROOT))
    assert r.returncode == 0, r.stderr[-800:]
    assert os.path.samefile(r.stdout.strip().splitlines()[-1], os.path.join(ROOT, "kaggle", "slots.py"))
