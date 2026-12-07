"""T13 diagnostic (Claude Science, 2026-12-07; for cc to push): why the r5 MOF-303 s1 pilot autoencoder differs from
r4's (every weight, relative 5e-10) while s0 and every other key are bit-identical. HASHES ONLY: no loss is printed or
written (blinding, PREREG 10). Each training is its own process with its own environment (the variables must be set
before torch loads), on the kit's code (the r5 phase-1 kit) and the pinned environment, exactly as piece_ae runs:

  asis-s0, asis-s1, asis-s1b   as r4 and r5 ran: OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 4, nothing else set
  t1-s1                         one thread, nothing else pinned                          (FULL only)
  aten-s1                       four threads, ATEN_CPU_CAPABILITY=default                 (FULL only)
  pinned-s1                     the T13 pins: one thread everywhere, MKL_DYNAMIC and OMP_DYNAMIC off,
                                MKL_CBWR=COMPATIBLE, ATEN_CPU_CAPABILITY=default (p3b/numerics.py)

Reading. H1: the session's CPU type sets the round-off. H2: four-thread training varies on one machine.
- asis-s1 != asis-s1b                         -> H2 (not reproducible on one machine at four threads).
- asis-s0 == 42e208d5 and asis-s1 == 52723613 -> this session has r4's CPU type.
- asis-s1 == 1c23b667                         -> r5's CPU type; H1 then predicts asis-s0 != 42e208d5.
- pinned-s1 equal in every session whatever cpu.model / cpu.isa -> the pins make the autoencoder CPU-independent.
Push it as two to four kernels (-a, -b, ...) until two CPU models appear; about 35-45 min per session with FULL = False,
60-75 min with FULL = True (the pinned run is the slow one).
"""
import glob, hashlib, json, os, subprocess, sys, time

FULL = True
KNOWN = {"42e208d599ca971e858d7ddd0c8d1686346e9889928e9c499d60c0fd5ebb250b": "s0 of r4 and r5",
         "527236138c37eae4134d563528c3c5cce329fd239d398f3b44ad2918270dbf1d": "s1 of r4",
         "1c23b667b10e48134f6f98ab6acc5843d6cdbf9d597b610955ba882820039fb5": "s1 of r5"}
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
NUMERIC = THREADS + ("MKL_DYNAMIC", "OMP_DYNAMIC", "MKL_CBWR", "ATEN_CPU_CAPABILITY", "MKL_ENABLE_INSTRUCTIONS",
                     "MKL_VERBOSE")
PINS1 = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_DYNAMIC": "FALSE",
         "OMP_DYNAMIC": "FALSE", "MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "default"}
VARIANTS = [("asis-s0", 0, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}),
            ("asis-s1", 1, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}),
            ("asis-s1b", 1, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})]
if FULL:
    VARIANTS += [("t1-s1", 1, {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}),
                 ("aten-s1", 1, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "ATEN_CPU_CAPABILITY": "default"})]
VARIANTS += [("pinned-s1", 1, PINS1)]

hits = glob.glob("/kaggle/input/**/p3b-reference-kit/**/kaggle/generate_chunk.py", recursive=True)
kit = os.path.dirname(os.path.dirname(hits[0]))
out = "/kaggle/working"
os.environ["P3B_PAPER1_DIR"] = os.path.join(kit, "paper1")
sys.path.insert(0, kit); sys.path.insert(0, os.path.join(kit, "kaggle"))
from p3b import envcheck
envcheck.ensure({'kernel': 'p3b-env-fa681caa', 'pins': {'numpy': '2.4.6', 'scipy': '1.17.1', 'torch': '2.12.0+cpu'}},
                "/kaggle/input", out)
import pilot_chunk                                       # torch loads in this parent only; children get their own env
data = pilot_chunk.stage_mounted("/kaggle/input", "/tmp/pd")


def env_for(extra):
    e = {k: v for k, v in os.environ.items() if k not in NUMERIC}
    e.update(extra)
    return e


def cpu():
    first = open("/proc/cpuinfo").read().split("\n\n")[0]
    kv = {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in first.splitlines() if ":" in l)}
    flags = set(kv.get("flags", "").split())
    try:
        lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    except OSError:
        lscpu = ""
    keep = ("Model name", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "CPU(s)", "Vendor ID", "Model:",
            "Stepping", "L3 cache", "Hypervisor vendor")
    return {"model": kv.get("model name"), "vendor": kv.get("vendor_id"), "family": kv.get("cpu family"),
            "model_id": kv.get("model"), "stepping": kv.get("stepping"), "logical_cpus": os.cpu_count(),
            "isa": {f: f in flags for f in ("avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni",
                                              "amx_tile")},
            "lscpu": [l.strip() for l in lscpu.splitlines() if l.strip().startswith(keep)]}


PROBE = ("import json, torch\n"
         "a = torch.randn(256, 256, dtype=torch.float64); b = a @ a\n"
         "print('PROBE ' + json.dumps({'torch': torch.__version__, 'threads': torch.get_num_threads(),\n"
         "      'aten': torch.backends.cpu.get_cpu_capability()}))\n")


def probe(extra):
    """torch's thread count and ATen capability under `extra`, and MKL's own header line (its code branch) and the
    first DGEMM line (its thread count, NThr) from MKL_VERBOSE."""
    p = subprocess.run([sys.executable, "-c", PROBE], env=env_for({**extra, "MKL_VERBOSE": "1"}), capture_output=True,
                       text=True, timeout=600)
    lines = (p.stdout + p.stderr).splitlines()
    res = {"returncode": p.returncode}
    for l in lines:
        if l.startswith("PROBE "):
            res.update(json.loads(l[6:]))
    res["mkl_header"] = next((l[:300] for l in lines if l.startswith("MKL_VERBOSE") and ("oneMKL" in l or "Intel(R) MKL" in l)), None)
    res["mkl_dgemm"] = next((l[:300] for l in lines if "DGEMM" in l), None)
    return res


res = {"cpu": cpu(), "kit_commit": (open(os.path.join(kit, "kit_commit.txt")).read().strip()
                                    if os.path.exists(os.path.join(kit, "kit_commit.txt")) else None),
       "known": KNOWN, "runs": {}}
print("CPU", json.dumps(res["cpu"]["model"]), json.dumps(res["cpu"]["isa"]), flush=True)
for name, seed, extra in VARIANTS:
    odir = os.path.join(out, name)
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(kit, "kaggle", "pilot_chunk.py"), "--piece", f"ae-A_MOF-303-s{seed}",
                        "--out", odir, "--data", data], env=env_for(extra), capture_output=True, text=True)
    pt = os.path.join(odir, f"ae_A_MOF-303_pilot_s{seed}.pt")
    sha = hashlib.sha256(open(pt, "rb").read()).hexdigest() if os.path.exists(pt) else None
    res["runs"][name] = {"seed": seed, "env": extra, "sha256": sha, "matches": KNOWN.get(sha), "returncode": p.returncode,
                         "minutes": round((time.time() - t0) / 60, 2), "stderr_tail": p.stderr[-300:] if p.returncode else "",
                         "probe": probe(extra)}
    print(name, sha, KNOWN.get(sha), res["runs"][name]["minutes"], "min", flush=True)
    json.dump(res, open(os.path.join(out, "t13_ae_repro.json"), "w"), indent=1)
r = res["runs"]
res["reading"] = {"same_session_4_threads_reproducible": r["asis-s1"]["sha256"] == r["asis-s1b"]["sha256"],
                  "cpu_type_like": ("r4" if r["asis-s1"]["matches"] == "s1 of r4" else
                                    "r5" if r["asis-s1"]["matches"] == "s1 of r5" else "neither"),
                  "s0_matches_r4_r5": r["asis-s0"]["matches"] == "s0 of r4 and r5"}
json.dump(res, open(os.path.join(out, "t13_ae_repro.json"), "w"), indent=1)
print("READING", json.dumps(res["reading"]), flush=True)
