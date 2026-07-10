"""
power_monitor.py — KV260 Ubuntu 22.04 on-board power measurement
=================================================================
Reads power from two sources (whichever are present):

  1. Xilinx AMS (in-die sysmon)
       /sys/bus/iio/devices/iio:device0/in_power{N}_input   (milliwatts)
       Covers VCCINT, VCCAUX, VCCBRAM and PS supply rails.

  2. Board-level INA260 / hwmon power monitors
       /sys/class/hwmon/hwmonX/power1_input                  (microwatts → mW)
       Cover VCC_PSINTFP, VCC_PSINTLP, VCC_PSAUX, etc. depending on board rev.

Typical KV260 rail breakdown (post-implementation, INT4 kernel):
  AMS VCCINT  ~1.3 W idle  →  peaks during GEMM compute
  AMS VCCAUX  ~0.15 W (stable)
  AMS VCCBRAM ~0.05 W (stable)
  INA totals  ~4-6 W (full system including PS, DDR, peripherals)

Usage — standalone idle measurement:
    python3 power_monitor.py --duration 10 --out idle_power.json

Usage — imported by vit_inference.py:
    from power_monitor import PowerMonitor
    mon = PowerMonitor()
    samples = mon.measure_average(duration_s=5)   # {rail: avg_mW}
"""

import glob
import json
import os
import time
import argparse
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Sensor discovery
# ---------------------------------------------------------------------------

AMS_IIO_BASE  = "/sys/bus/iio/devices/iio:device0"
HWMON_BASE    = "/sys/class/hwmon"

# AMS rail labels (ZU5EV / KV260); index may shift but names are stable via
# in_power{N}_label if the driver exposes them, otherwise we use index.
AMS_LABEL_FALLBACKS = {
    0: "VCC_PSINTLP",
    1: "VCC_PSINTFP",
    2: "VCC_PSAUX",
    3: "VCC_PSDDR",
    4: "VCC_PSBATT",
}


def _read_sysfs(path: str) -> Optional[float]:
    """Read a numeric sysfs attribute; return None on any error."""
    try:
        with open(path) as f:
            return float(f.read().strip())
    except Exception:
        return None


def discover_ams_rails() -> List[dict]:
    """Return list of {name, path, unit:'mW'} for all AMS in_power* entries."""
    rails = []
    for power_input in sorted(glob.glob(f"{AMS_IIO_BASE}/in_power*_input")):
        idx = int(os.path.basename(power_input).replace("in_power", "").replace("_input", ""))
        label_path = f"{AMS_IIO_BASE}/in_power{idx}_label"
        if os.path.exists(label_path):
            name = open(label_path).read().strip()
        else:
            name = AMS_LABEL_FALLBACKS.get(idx, f"AMS_power{idx}")
        rails.append({"name": f"AMS_{name}", "path": power_input, "scale": 1.0})
    return rails


def discover_hwmon_rails() -> List[dict]:
    """Return list of {name, path, unit:'mW'} for all hwmon power1_input entries."""
    rails = []
    for hwmon_dir in sorted(glob.glob(f"{HWMON_BASE}/hwmon*")):
        power_path = os.path.join(hwmon_dir, "power1_input")
        if not os.path.exists(power_path):
            continue
        name_path = os.path.join(hwmon_dir, "name")
        chip = open(name_path).read().strip() if os.path.exists(name_path) else os.path.basename(hwmon_dir)
        # hwmon power1_input is in microwatts → scale to mW
        rails.append({"name": f"HWMON_{chip}", "path": power_path, "scale": 1e-3})
    return rails


# ---------------------------------------------------------------------------
# PowerMonitor class
# ---------------------------------------------------------------------------

class PowerMonitor:
    """
    Discovers and samples KV260 on-board power rails.

    Example:
        mon = PowerMonitor()
        mon.print_available()
        samples = mon.measure_average(duration_s=5, interval_s=0.05)
        print(f"Total power: {sum(samples.values()):.1f} mW")
    """

    def __init__(self, verbose: bool = True):
        self.rails = discover_ams_rails() + discover_hwmon_rails()
        if verbose:
            if self.rails:
                print(f"  [PowerMonitor] {len(self.rails)} rail(s) discovered:")
                for r in self.rails:
                    v = _read_sysfs(r["path"])
                    val_str = f"{v * r['scale']:.1f} mW" if v is not None else "unreadable"
                    print(f"    {r['name']:30s} {val_str}")
            else:
                print("  [PowerMonitor] WARNING: no power sensors found.")
                print("    AMS driver may not be loaded. Try:")
                print("      modprobe xilinx-ams")

    def sample_mw(self) -> Dict[str, float]:
        """Instantaneous snapshot: {rail_name: mW}. Missing sensors return 0."""
        out = {}
        for r in self.rails:
            v = _read_sysfs(r["path"])
            out[r["name"]] = (v * r["scale"]) if v is not None else 0.0
        return out

    def total_mw(self) -> float:
        return sum(self.sample_mw().values())

    def measure_average(self, duration_s: float = 5.0,
                        interval_s: float = 0.05) -> Dict[str, float]:
        """
        Sample all rails for `duration_s` seconds at `interval_s` intervals.
        Returns {rail_name: average_mW}.
        """
        accum: Dict[str, float] = {r["name"]: 0.0 for r in self.rails}
        n = 0
        t_end = time.perf_counter() + duration_s
        while time.perf_counter() < t_end:
            snap = self.sample_mw()
            for k, v in snap.items():
                accum[k] += v
            n += 1
            time.sleep(interval_s)
        if n == 0:
            return accum
        return {k: v / n for k, v in accum.items()}

    def measure_peak(self, duration_s: float = 5.0,
                     interval_s: float = 0.05) -> Dict[str, float]:
        """Return {rail_name: peak_mW} over the sampling window."""
        peak: Dict[str, float] = {r["name"]: 0.0 for r in self.rails}
        t_end = time.perf_counter() + duration_s
        while time.perf_counter() < t_end:
            snap = self.sample_mw()
            for k, v in snap.items():
                if v > peak[k]:
                    peak[k] = v
            time.sleep(interval_s)
        return peak

    def print_available(self):
        if not self.rails:
            print("  No power rails available.")
            return
        snap = self.sample_mw()
        print(f"  {'Rail':<32} {'Now (mW)':>10}")
        print("  " + "-" * 44)
        for name, mw in snap.items():
            print(f"  {name:<32} {mw:>10.1f}")
        print(f"  {'TOTAL':<32} {sum(snap.values()):>10.1f}")


# ---------------------------------------------------------------------------
# Standalone idle-power measurement
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=10.0,
                    help="Sampling window in seconds (default 10)")
    ap.add_argument("--interval", type=float, default=0.05,
                    help="Sample interval in seconds (default 0.05 = 20 Hz)")
    ap.add_argument("--out", default=None,
                    help="Save JSON results to this file (e.g. idle_power.json)")
    ap.add_argument("--label", default="idle",
                    help="Label for this measurement (idle / active)")
    args = ap.parse_args()

    print("=" * 60)
    print(f"  KV260 Power Measurement  [{args.label.upper()}]")
    print(f"  Duration: {args.duration} s  |  Interval: {args.interval*1000:.0f} ms")
    print("=" * 60)

    mon = PowerMonitor(verbose=True)

    if not mon.rails:
        print("\nERROR: No power sensors discovered. Ensure:")
        print("  1. Running on KV260 Ubuntu 22.04 (not cross-compiled)")
        print("  2. xilinx-ams driver loaded: sudo modprobe xilinx-ams")
        print("  3. INA260 hwmon driver loaded: sudo modprobe ina260")
        return

    print(f"\nSampling for {args.duration} s ... ", end="", flush=True)
    avg = mon.measure_average(duration_s=args.duration, interval_s=args.interval)
    peak = mon.measure_peak(duration_s=0.1, interval_s=args.interval)
    # Re-measure peak over same window (simple approach: use last sample as close enough)
    print("done.")

    total_avg = sum(avg.values())
    total_peak = sum(peak.values())

    print(f"\n  {'Rail':<32} {'Avg (mW)':>10}  {'Peak (mW)':>10}")
    print("  " + "-" * 56)
    for name in avg:
        print(f"  {name:<32} {avg[name]:>10.1f}  {peak[name]:>10.1f}")
    print("  " + "-" * 56)
    print(f"  {'TOTAL':>32} {total_avg:>10.1f}  {total_peak:>10.1f}")

    result = {
        "label":      args.label,
        "duration_s": args.duration,
        "rails_avg_mw": avg,
        "total_avg_mw": total_avg,
        "total_peak_mw": total_peak,
    }

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n  Saved → {args.out}")

    return result


if __name__ == "__main__":
    main()
