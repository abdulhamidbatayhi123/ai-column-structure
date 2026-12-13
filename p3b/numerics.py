"""Numerical reproducibility of the Kaggle kernels (T13, Claude Science, 2026-12-07).

A float64 CPU training run is bit-reproducible only when every kernel does the same arithmetic in the same order.
PyTorch does not promise that across platforms, and oneMKL promises it (Conditional Numerical Reproducibility, CNR)
only on a fixed number of threads and a fixed instruction-set code branch; otherwise both choose their kernels at run
time from the CPU they find, and MKL may also lower its thread count to the physical cores (MKL_DYNAMIC). Kaggle
sessions do not all run on the same CPU. The r4 and r5 MOF-303 s1 pilot autoencoders (same code, data, seed, kit and
pinned environment, four threads) differ in every weight at round-off level (relative 5e-10), while the other seven
autoencoder pairs are bit-identical, and nothing recorded which CPU each session had.

The Kaggle diagnostic (results/t13_diag, kernels a to c) found the cause: r5's session ran on an AMD EPYC 7B12, r4's
on an Intel Xeon (model 79), and the same CPU type reproduces the weights bit for bit. Pinning MKL's code branch and
ATen's kernel level (MKL_CBWR=COMPATIBLE, ATEN_CPU_CAPABILITY=default) did not make them CPU-independent and cost
about 2.8 times a plain one-thread run, so nothing is pinned (captain ruling B3 of 2026-12-12, option P2): autoencoder
jobs run on one thread, and every run records its CPU and settings (`cpu_record`, which reads the variables of
RECORD_VARS without setting them) and its weights' SHA-256 (`params_sha256`), so two runs can be compared epoch by
epoch without recording a loss (blinding). Every later piece and cell is tied to its autoencoder by SHA-256.
"""
from __future__ import annotations

import hashlib
import os
import platform
import sys

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# recorded as the session has them (none is set by the kit except the thread counts, in kaggle/run_queue.py)
RECORD_VARS = ("MKL_CBWR", "MKL_DYNAMIC", "OMP_DYNAMIC", "ATEN_CPU_CAPABILITY") + THREAD_VARS
ISA_FLAGS = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "amx_tile")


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
