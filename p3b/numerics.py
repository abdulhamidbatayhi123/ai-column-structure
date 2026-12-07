"""Numerical reproducibility of the Kaggle kernels (T13, Claude Science, 2026-12-07).

A float64 CPU training run is bit-reproducible only when every kernel does the same arithmetic in the same order.
PyTorch does not promise that across platforms, and oneMKL promises it (Conditional Numerical Reproducibility, CNR)
only on a fixed number of threads and a fixed instruction-set code branch; otherwise both choose their kernels at run
time from the CPU they find, and MKL may also lower its thread count to the physical cores (MKL_DYNAMIC). Kaggle
sessions do not all run on the same CPU. The r4 and r5 MOF-303 s1 pilot autoencoders (same code, data, seed, kit and
pinned environment, four threads) differ in every weight at round-off level (relative 5e-10), while the other seven
autoencoder pairs are bit-identical, and nothing recorded which CPU each session had.

`pin_env` fixes, in a job's environment before torch or numpy is loaded: every thread count, with dynamic adjustment
off; MKL's code branch (COMPATIBLE, the one branch oneMKL honours on Intel and non-Intel CPUs alike); and ATen's kernel
level (ATEN_CPU_CAPABILITY=default). It costs speed (no AVX2/AVX-512 kernels), so only jobs marked "pinned" get it:
the autoencoders, whose SHA-256 every later piece and cell checks. `cpu_record` records the CPU and settings of a run,
and `params_sha256` the weights, so two runs can be compared epoch by epoch without recording a loss (blinding).
Whether the pins make the hash independent of the Kaggle CPU is checked on Kaggle (results/t13_diag).
"""
from __future__ import annotations

import hashlib
import os
import platform
import sys

PINS = {"MKL_CBWR": "COMPATIBLE", "MKL_DYNAMIC": "FALSE", "OMP_DYNAMIC": "FALSE", "ATEN_CPU_CAPABILITY": "default"}
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
RECORD_VARS = tuple(PINS) + THREAD_VARS
ISA_FLAGS = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "amx_tile")


def pin_vars(threads: int = 1) -> dict:
    """The environment of a pinned job: PINS, and every thread count at `threads`."""
    return {**PINS, **{v: str(int(threads)) for v in THREAD_VARS}}


def pin_env(threads: int = 1, env=None) -> dict:
    """Set pin_vars(threads) in `env` (os.environ by default) and return them. Call it before torch or numpy is
    loaded: the libraries read these variables once, when they load or first dispatch."""
    vals = pin_vars(threads)
    (os.environ if env is None else env).update(vals)
    return vals


def _cpuinfo(path: str = "/proc/cpuinfo") -> dict:
    with open(path) as f:
        first = f.read().split("\n\n")[0]
    kv = {}
    for line in first.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
    flags = set(kv.get("flags", "").split())
    return {"model": kv.get("model name"), "vendor": kv.get("vendor_id"), "family": kv.get("cpu family"),
            "model_id": kv.get("model"), "stepping": kv.get("stepping"), "siblings": kv.get("siblings"),
            "cores": kv.get("cpu cores"), "isa": {f: f in flags for f in ISA_FLAGS}}


def cpu_record() -> dict:
    """The CPU and numerical settings of this process: model, vendor and the vector-ISA flags that decide which kernels
    MKL and ATen dispatch to; logical CPUs, affinity and cores per socket (MKL's thread count); the variables of
    RECORD_VARS; and, when torch is loaded, its intra-op threads and ATen CPU capability."""
    rec = {"machine": platform.machine(), "logical_cpus": os.cpu_count(),
           "env": {v: os.environ.get(v) for v in RECORD_VARS}}
    try:
        rec["affinity"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        rec["affinity"] = None
    try:
        rec.update(_cpuinfo())
    except OSError:                                      # not Linux: what the platform module knows
        rec["model"] = platform.processor() or None
    torch = sys.modules.get("torch")
    if torch is not None:
        rec["torch_threads"] = torch.get_num_threads()
        try:
            rec["aten_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
        except Exception:                                # noqa: BLE001 (older torch: recorded as unknown)
            rec["aten_cpu_capability"] = None
    return rec


def params_sha256(module) -> str:
    """SHA-256 of a module's state (state_dict order; names and raw bytes): equal hashes are bit-identical weights.
    It only reads the weights, so a run that records it computes exactly what one that does not would."""
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
