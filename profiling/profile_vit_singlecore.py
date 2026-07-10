"""
profile_vit_singlecore.py — DeiT-Tiny CPU profiling pinned to a single core
=============================================================================
Forces the whole forward pass (model load + inference) onto exactly one
logical CPU, to emulate a single-core CPU regardless of how many cores the
host machine actually has:

  1. Thread-pool env vars (OMP/MKL/OPENBLAS/... = 1) set before numpy/torch
     import — BLAS libraries cache their thread count at load time, so this
     MUST happen first.
  2. torch.set_num_threads(1) / set_num_interop_threads(1) — belt-and-braces
     in case a BLAS backend ignores the env vars.
  3. OS-level affinity pinned to one logical CPU (psutil, cross-platform) —
     stops the scheduler from migrating/parallelizing across cores even if
     some C extension spawns its own threads.

Outputs:
  - End-to-end latency stats (mean/median/min/max/std/p95) over N runs
  - torch.profiler operator-level breakdown (self CPU time, calls, % total)
  - CSV export of both tables

Usage:
  python profile_vit_singlecore.py --runs 30 --warmup 5
"""

import os
import sys

# ---------------------------------------------------------------------------
# STEP 1: force single-threaded BLAS/OpenMP BEFORE numpy/torch are imported.
# ---------------------------------------------------------------------------
for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_env] = "1"

import argparse
import csv
import time

import numpy as np
import psutil
import torch
from torch.profiler import profile, ProfilerActivity


def pin_to_single_core(core_id: int = 0):
    """Pin this process to exactly one logical CPU. Cross-platform via psutil
    (wraps SetProcessAffinityMask on Windows, sched_setaffinity on Linux)."""
    p = psutil.Process()
    try:
        p.cpu_affinity([core_id])
        actual = p.cpu_affinity()
        print(f"  Process affinity pinned to logical CPU {core_id}: {actual}")
    except AttributeError:
        print("  WARNING: psutil.Process.cpu_affinity not supported on this OS "
              "(e.g. macOS) — falling back to thread-count limiting only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30, help="Timed inference runs")
    ap.add_argument("--warmup", type=int, default=5, help="Untimed warmup runs")
    ap.add_argument("--core", type=int, default=0, help="Logical CPU index to pin to")
    ap.add_argument("--model", default="facebook/deit-tiny-patch16-224")
    ap.add_argument("--out_prefix", default="vit_singlecore_profile")
    args = ap.parse_args()

    print("=" * 70)
    print("  DeiT-Tiny CPU profiling — pinned to a SINGLE logical core")
    print("=" * 70)

    pin_to_single_core(args.core)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"  torch.get_num_threads()         = {torch.get_num_threads()}")
    print(f"  torch.get_num_interop_threads() = {torch.get_num_interop_threads()}")

    from transformers import AutoModelForImageClassification

    print(f"\nLoading model: {args.model} ...")
    model = AutoModelForImageClassification.from_pretrained(args.model)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)

    # -----------------------------------------------------------------
    # Warmup (untimed) — lets any lazy init / caching settle
    # -----------------------------------------------------------------
    print(f"\nWarmup: {args.warmup} runs ...")
    with torch.no_grad():
        for _ in range(args.warmup):
            model(dummy_input)

    # -----------------------------------------------------------------
    # Timed end-to-end latency
    # -----------------------------------------------------------------
    print(f"Timed runs: {args.runs} ...")
    latencies_ms = []
    with torch.no_grad():
        for i in range(args.runs):
            t0 = time.perf_counter()
            model(dummy_input)
            latencies_ms.append((time.perf_counter() - t0) * 1000)

    lat = np.array(latencies_ms)
    print("\n" + "=" * 70)
    print("  End-to-end latency (single core)")
    print("=" * 70)
    stats = {
        "mean_ms":   float(lat.mean()),
        "median_ms": float(np.median(lat)),
        "min_ms":    float(lat.min()),
        "max_ms":    float(lat.max()),
        "std_ms":    float(lat.std()),
        "p95_ms":    float(np.percentile(lat, 95)),
    }
    for k, v in stats.items():
        print(f"  {k:12s}: {v:8.2f} ms")

    with open(f"{args.out_prefix}_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value_ms"])
        for k, v in stats.items():
            w.writerow([k, v])
        w.writerow(["n_runs", args.runs])
        w.writerow(["n_warmup", args.warmup])
        w.writerow(["pinned_core", args.core])
    print(f"\n  Saved -> {args.out_prefix}_summary.csv")

    # -----------------------------------------------------------------
    # Operator-level profiling (torch.profiler), single core
    # -----------------------------------------------------------------
    print("\nRunning torch.profiler pass (operator-level breakdown) ...")
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            for _ in range(10):
                model(dummy_input)

    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
    print("\n" + "=" * 70)
    print("  Top operators by self CPU time (10 runs, single core)")
    print("=" * 70)
    print(table)

    with open(f"{args.out_prefix}_ops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op_name", "calls", "self_cpu_time_total_us", "cpu_time_total_us",
                    "avg_self_cpu_time_us"])
        for evt in prof.key_averages():
            w.writerow([
                evt.key, evt.count,
                evt.self_cpu_time_total, evt.cpu_time_total,
                evt.self_cpu_time_total / evt.count if evt.count else 0.0,
            ])
    print(f"\n  Saved -> {args.out_prefix}_ops.csv")

    print("\nDone.")


if __name__ == "__main__":
    main()
