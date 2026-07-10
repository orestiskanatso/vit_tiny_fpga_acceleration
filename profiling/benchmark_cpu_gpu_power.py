"""
benchmark_cpu_gpu_power.py — DeiT-Tiny CPU/GPU latency + power benchmark (Windows)
====================================================================================
Runs DeiT-Tiny (facebook/deit-tiny-patch16-224) inference on CPU or CUDA GPU while
a background thread samples power at a fixed interval, then reports average power,
energy per inference, and latency stats. This is the Windows-host counterpart to
the KV260 on-board power measurement in vit_inference.py --measure_power.

Power sources (--power_source):
  auto   (default) — GPU: NVIDIA NVML via pynvml (nvidia-smi's own power.draw
         reading). CPU: LibreHardwareMonitorLib.dll "Power Package"/SMU sensor
         via pythonnet — REQUIRES running as Administrator (MSR access) plus
         pip install pythonnet and LibreHardwareMonitorLib.dll next to this
         script (or --lhm_dll <path>). If unavailable, falls back to
         latency-only — never fabricates a power number.
  manual — for a physical wall-outlet meter with no digital/API interface
         (e.g. a Kill-A-Watt). The script pauses at idle and again during a
         sustained inference run, tells you when to read the meter, and
         prompts you to type the wattage you observed. Use --manual_duration
         to control how long the active phase runs so you have time to read
         a stable value (default 20s).
  none   — skip power measurement, latency only.

Usage:
  python benchmark_cpu_gpu_power.py --device cpu  --runs 300 --warmup 5
  python benchmark_cpu_gpu_power.py --device cuda --runs 300 --warmup 5
  python benchmark_cpu_gpu_power.py --device cpu --lhm_dll C:\\tools\\LibreHardwareMonitorLib.dll
  python benchmark_cpu_gpu_power.py --device cpu --power_source manual --manual_duration 30
"""

import argparse
import csv
import json
import os
import threading
import time

import numpy as np
import torch


# ---------------------------------------------------------------------------
# GPU power sampler (NVML)
# ---------------------------------------------------------------------------

class GpuPowerSampler:
    def __init__(self, device_index: int = 0):
        self.available = False
        self.handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.pynvml = pynvml
            self.available = True
            name = pynvml.nvmlDeviceGetName(self.handle)
            if isinstance(name, bytes):
                name = name.decode()
            print(f"  [GPU power] NVML ready — {name}")
        except Exception as e:
            print(f"  [GPU power] unavailable ({e}) — install with: pip install pynvml")

    def sample_w(self) -> float:
        """Returns instantaneous power draw in Watts."""
        if not self.available:
            return 0.0
        return self.pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0


# ---------------------------------------------------------------------------
# CPU power sampler (LibreHardwareMonitor via pythonnet)
# ---------------------------------------------------------------------------

class CpuPowerSampler:
    def __init__(self, dll_path: str = None):
        self.available = False
        self.computer = None
        self.SensorType = None

        candidates = [dll_path] if dll_path else []
        candidates += [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "LibreHardwareMonitorLib.dll"),
            "LibreHardwareMonitorLib.dll",
        ]
        found = next((p for p in candidates if p and os.path.exists(p)), None)
        if not found:
            print("  [CPU power] LibreHardwareMonitorLib.dll not found — CPU power "
                  "will NOT be measured (latency only). Download it from "
                  "https://github.com/LibreHardwareMonitor/LibreHardwareMonitor/releases "
                  "and pass --lhm_dll <path>, or place it next to this script.")
            return

        try:
            import ctypes
            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            is_admin = None
        if is_admin is False:
            print("  [CPU power] WARNING: this process is NOT elevated "
                  "(ctypes.windll.shell32.IsUserAnAdmin() == False). Power sensors will "
                  "read 0 — you must launch the terminal itself via 'Run as administrator' "
                  "(right-click the terminal icon), not just run the script normally.")
        elif is_admin is True:
            print("  [CPU power] process is elevated (IsUserAnAdmin() == True).")

        try:
            import clr  # pythonnet
            clr.AddReference(found)
            from LibreHardwareMonitor.Hardware import Computer, HardwareType, SensorType
            self.HardwareType = HardwareType
            self.SensorType = SensorType
            self.computer = Computer()
            self.computer.IsCpuEnabled = True
            self.computer.Open()
            self.available = True
            print(f"  [CPU power] LibreHardwareMonitor loaded from {found}")

            # Diagnostic dump: list every sensor found on the CPU hardware object
            # so we can see exactly what's exposed vs. what's returning null/0.
            cpu_hw = [hw for hw in self.computer.Hardware if hw.HardwareType == HardwareType.Cpu]
            if not cpu_hw:
                print("  [CPU power] WARNING: no CPU hardware object detected at all — "
                      "LHM's driver likely failed to attach.")
            for hw in cpu_hw:
                hw.Update()
                print(f"  [CPU power] detected: {hw.Name}")
                power_sensors = [s for s in hw.Sensors if s.SensorType == SensorType.Power]
                if not power_sensors:
                    print("  [CPU power] WARNING: zero Power-type sensors exposed for this CPU "
                          "(driver attached, but no MSR/SMU power readout — often means the "
                          "WinRing0 kernel driver failed to load even though the process is "
                          "elevated, e.g. blocked by Secure Boot / driver signature enforcement / "
                          "HVCI).")
                for s in power_sensors:
                    print(f"  [CPU power]   sensor: '{s.Name}' = {s.Value}")
        except Exception as e:
            print(f"  [CPU power] failed to init ({e!r}) — is pythonnet installed? "
                  "pip install pythonnet. CPU power will NOT be measured.")

    def sample_w(self) -> float:
        """Returns CPU package power in Watts (0.0 if unavailable/unreadable)."""
        if not self.available:
            return 0.0
        total = 0.0
        for hw in self.computer.Hardware:
            if hw.HardwareType != self.HardwareType.Cpu:
                continue
            hw.Update()
            for sensor in hw.Sensors:
                if sensor.SensorType == self.SensorType.Power and sensor.Value is not None:
                    # AMD Ryzen exposes "CPU Total"/"Core (SMU)" style names via LHM
                    # rather than Intel's literal "CPU Package" — take the max single
                    # power sensor found so we don't double count per-core subsensors.
                    total = max(total, float(sensor.Value))
        return total


# ---------------------------------------------------------------------------
# Manual wall-outlet meter (e.g. Kill-A-Watt) — no API, user reads and types it in
# ---------------------------------------------------------------------------

class ManualPowerSampler:
    """No digital interface — the user reads a physical wall-outlet meter and
    types the value in. Unlike GpuPowerSampler/CpuPowerSampler this doesn't
    produce a continuous stream of samples; watch_and_prompt() blocks for
    `duration_s` (so the reading has time to settle), then asks once."""

    available = True  # always "available" — just needs a human at the keyboard

    @staticmethod
    def watch_and_prompt(label: str, duration_s: float) -> float:
        if duration_s > 0:
            print(f"\n  [WALL METER] Watch the meter now for: {label}")
            t0 = time.perf_counter()
            while True:
                elapsed = time.perf_counter() - t0
                remaining = duration_s - elapsed
                if remaining <= 0:
                    break
                print(f"\r  [WALL METER] {remaining:5.1f}s remaining — note the steady-state "
                      f"reading before it hits zero ...", end="", flush=True)
                time.sleep(min(1.0, remaining))
            print()
        else:
            print(f"\n  [WALL METER] {label}")
        while True:
            raw = input(f"  [WALL METER] Enter the wattage you saw for '{label}' (W): ").strip()
            try:
                return float(raw)
            except ValueError:
                print("    Not a number — try again, e.g. 45.2")


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--model", default="facebook/deit-tiny-patch16-224")
    ap.add_argument("--runs", type=int, default=300,
                     help="Timed runs (default 300 — needs to be large enough that the "
                          "active-sampling window comfortably exceeds --interval)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--interval", type=float, default=0.05, help="Power sampling interval (s), default 20 Hz")
    ap.add_argument("--lhm_dll", default=None, help="Path to LibreHardwareMonitorLib.dll")
    ap.add_argument("--idle_duration", type=float, default=5.0,
                     help="Seconds to sample/watch idle power before inference (default 5)")
    ap.add_argument("--power_source", choices=["auto", "manual", "none"], default="auto",
                     help="'auto': NVML (GPU) / LibreHardwareMonitor (CPU). "
                          "'manual': prompt for wall-outlet meter readings. "
                          "'none': latency only.")
    ap.add_argument("--manual_duration", type=float, default=20.0,
                     help="--power_source manual only: minimum wall-clock seconds to keep "
                          "running inference so you have time to read the wall meter (default 20)")
    ap.add_argument("--out_prefix", default="cpu_gpu_power_benchmark")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("ERROR: --device cuda requested but torch.cuda.is_available() is False.")

    print("=" * 70)
    print(f"  DeiT-Tiny power benchmark — device={args.device}")
    print("=" * 70)

    gpu_sampler = None
    cpu_sampler = None
    manual_sampler = None
    if args.power_source == "manual":
        manual_sampler = ManualPowerSampler()
        print("  [power] manual wall-outlet mode — you will be prompted to read the meter.")
    elif args.power_source == "auto":
        gpu_sampler = GpuPowerSampler() if args.device == "cuda" else None
        cpu_sampler = CpuPowerSampler(args.lhm_dll) if args.device == "cpu" else None
    # power_source == "none": all three stay None

    from transformers import AutoModelForImageClassification
    print(f"\nLoading model: {args.model} ...")
    model = AutoModelForImageClassification.from_pretrained(args.model)
    model.eval().to(args.device)
    dummy_input = torch.randn(1, 3, 224, 224, device=args.device)

    print(f"\nWarmup: {args.warmup} runs ...")
    with torch.no_grad():
        for _ in range(args.warmup):
            model(dummy_input)
            if args.device == "cuda":
                torch.cuda.synchronize()

    is_manual = manual_sampler is not None
    have_power = is_manual or \
                 (gpu_sampler is not None and gpu_sampler.available) or \
                 (cpu_sampler is not None and cpu_sampler.available)

    def _sample_power_once() -> float:
        if gpu_sampler is not None:
            return gpu_sampler.sample_w()
        if cpu_sampler is not None:
            return cpu_sampler.sample_w()
        return 0.0

    # -----------------------------------------------------------------
    # Idle baseline — model loaded, device idle, no inference running.
    # -----------------------------------------------------------------
    idle_samples = []
    idle_avg_w = 0.0
    if is_manual and args.idle_duration > 0:
        idle_avg_w = manual_sampler.watch_and_prompt(
            "IDLE (model loaded, no inference running)", args.idle_duration)
        idle_samples = [idle_avg_w]
    elif have_power and args.idle_duration > 0:
        print(f"\nSampling idle power for {args.idle_duration:.1f} s "
              f"(model loaded, no inference) ...")
        t_idle_start = time.perf_counter()
        while time.perf_counter() - t_idle_start < args.idle_duration:
            idle_samples.append(_sample_power_once())
            time.sleep(args.interval)
        idle_avg_w = float(np.mean(idle_samples)) if idle_samples else 0.0
        print(f"  P_idle = {idle_avg_w:.2f} W  ({len(idle_samples)} samples)")

    # -----------------------------------------------------------------
    # Active/inference period — background sampling thread for auto sources,
    # or a single post-hoc prompt for the manual wall-meter source.
    # -----------------------------------------------------------------
    samples = []  # list of (timestamp, watts) — only populated for auto sources
    stop_flag = threading.Event()

    def _sampler_loop():
        while not stop_flag.is_set():
            t = time.perf_counter()
            samples.append((t, _sample_power_once()))
            time.sleep(args.interval)

    if is_manual:
        print(f"\n  [WALL METER] Starting a sustained inference run "
              f"(>= {args.manual_duration:.0f}s) so you have time to read the meter.")
    elif have_power:
        print(f"\nStarting power sampling thread (interval={args.interval*1000:.0f} ms) ...")
        sampler_thread = threading.Thread(target=_sampler_loop, daemon=True)
        sampler_thread.start()
    else:
        print("\nWARNING: no power source available — only latency will be reported.")

    min_duration_s = args.manual_duration if is_manual else 0.0
    print(f"\nTimed runs: {args.runs}"
          f"{f' (extended to >= {min_duration_s:.0f}s wall clock)' if min_duration_s else ''} ...")
    latencies_ms = []
    t_bench_start = time.perf_counter()
    with torch.no_grad():
        i = 0
        while True:
            t0 = time.perf_counter()
            model(dummy_input)
            if args.device == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000)
            i += 1
            elapsed = time.perf_counter() - t_bench_start
            if i >= args.runs and elapsed >= min_duration_s:
                break
    t_bench_end = time.perf_counter()
    n_runs_executed = i

    active_avg_w = None
    if is_manual:
        active_avg_w = manual_sampler.watch_and_prompt(
            "ACTIVE (continuous inference just finished)", 0.0)
    elif have_power:
        stop_flag.set()
        sampler_thread.join(timeout=2 * args.interval + 1)

    # -----------------------------------------------------------------
    # Latency stats
    # -----------------------------------------------------------------
    lat = np.array(latencies_ms)
    print("\n" + "=" * 70)
    print(f"  End-to-end latency ({args.device})")
    print("=" * 70)
    lat_stats = {
        "mean_ms":   float(lat.mean()),
        "median_ms": float(np.median(lat)),
        "min_ms":    float(lat.min()),
        "max_ms":    float(lat.max()),
        "std_ms":    float(lat.std()),
        "p95_ms":    float(np.percentile(lat, 95)),
    }
    for k, v in lat_stats.items():
        print(f"  {k:12s}: {v:8.2f} ms")

    # -----------------------------------------------------------------
    # Power / energy report
    # -----------------------------------------------------------------
    power_stats = None
    have_active_reading = is_manual or (have_power and samples)
    if have_active_reading:
        duration_s = t_bench_end - t_bench_start
        if is_manual:
            avg_w = float(active_avg_w)
            peak_w = avg_w  # a single human-read value — no peak concept
            n_active_samples = 1
            source_label = "MANUAL wall-outlet meter"
        else:
            watts = np.array([w for _, w in samples])
            avg_w = float(watts.mean())
            peak_w = float(watts.max())
            n_active_samples = len(samples)
            source_label = "GPU NVML" if gpu_sampler else "CPU LibreHardwareMonitor"

        avg_accel_w = avg_w - idle_avg_w  # active minus idle baseline
        energy_j = avg_w * duration_s
        energy_accel_j = avg_accel_w * duration_s
        energy_per_run_j = energy_j / n_runs_executed
        energy_accel_per_run_j = energy_accel_j / n_runs_executed

        power_stats = {
            "source": source_label,
            "n_samples": n_active_samples,
            "n_idle_samples": len(idle_samples),
            "idle_avg_w": idle_avg_w,
            "active_avg_w": avg_w,
            "active_peak_w": peak_w,
            "delta_w": avg_accel_w,
            "duration_s": duration_s,
            "energy_total_j": energy_j,
            "energy_per_inference_j": energy_per_run_j,
            "energy_delta_total_j": energy_accel_j,
            "energy_delta_per_inference_j": energy_accel_per_run_j,
        }

        print("\n" + "=" * 70)
        print(f"  Power / energy ({source_label})")
        print("=" * 70)
        print(f"  Idle samples / duration : {len(idle_samples)} / {args.idle_duration:.1f} s")
        print(f"  Active samples          : {n_active_samples}")
        print(f"  Runs executed           : {n_runs_executed}")
        print(f"  P_idle                  : {idle_avg_w:7.2f} W")
        print(f"  P_active (avg)          : {avg_w:7.2f} W")
        print(f"  P_active (peak)         : {peak_w:7.2f} W")
        print(f"  P_delta = active-idle   : {avg_accel_w:+7.2f} W  "
              f"({'workload power' if avg_accel_w > 0 else 'no measurable increase'})")
        print(f"  Benchmark duration      : {duration_s:7.2f} s")
        print(f"  Energy (total, active)  : {energy_j:7.2f} J")
        print(f"  Energy (total, delta)   : {energy_accel_j:7.2f} J")
        print(f"  Energy/inference (active): {energy_per_run_j*1000:7.1f} mJ")
        print(f"  Energy/inference (delta) : {energy_accel_per_run_j*1000:7.1f} mJ")
        if is_manual:
            print("  NOTE: manual readings are single human-read values, not statistically "
                  "averaged — treat as approximate, and prefer a meter with a hold/avg "
                  "function if available.")
    else:
        print("\n  No power data collected.")

    # -----------------------------------------------------------------
    # Save CSV + JSON
    # -----------------------------------------------------------------
    with open(f"{args.out_prefix}_{args.device}_latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "latency_ms"])
        for i, v in enumerate(latencies_ms):
            w.writerow([i, v])

    if samples:
        with open(f"{args.out_prefix}_{args.device}_power_samples.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_s", "power_w"])
            t0 = samples[0][0]
            for t, watt in samples:
                w.writerow([t - t0, watt])

    summary = {
        "device": args.device,
        "model": args.model,
        "power_source": args.power_source,
        "runs_requested": args.runs,
        "runs_executed": n_runs_executed,
        "warmup": args.warmup,
        "latency": lat_stats,
        "power": power_stats,
    }
    with open(f"{args.out_prefix}_{args.device}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved -> {args.out_prefix}_{args.device}_latency.csv")
    if samples:
        print(f"Saved -> {args.out_prefix}_{args.device}_power_samples.csv")
    print(f"Saved -> {args.out_prefix}_{args.device}_summary.json")
    print("\nDone.")


if __name__ == "__main__":
    main()
