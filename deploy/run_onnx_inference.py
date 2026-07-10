"""
run_onnx_inference.py — "best possible software" DeiT-Tiny baseline on the KV260 PS
=====================================================================================
Runs the FULL model (patch embed, attention, LayerNorm, MLP, classifier) through
ONNX Runtime's CPU execution provider (MLAS, NEON-accelerated on ARM). Use this as
the fair software baseline instead of the intentionally-unoptimized `--cpu_only`
path in vit_inference.py (which emulates the FPGA kernel's raw INT4 math in plain
NumPy with no BLAS/vectorization).

One-time setup (dev machine, needs internet/HF access):
    pip install optimum[exporters] onnxruntime
    optimum-cli export onnx --model facebook/deit-tiny-patch16-224 \\
        --task image-classification deit_tiny_onnx/
    python -c "
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('deit_tiny_onnx/model.onnx', 'deit_tiny_onnx/model_int8.onnx',
                  weight_type=QuantType.QInt8)
"
    scp -r deit_tiny_onnx/ ubuntu@<kv260-ip>:~/vit_accel/

One-time setup (KV260 board):
    sudo pip3 install onnxruntime pillow numpy

Run:
    python3 run_onnx_inference.py --model deit_tiny_onnx/model_int8.onnx \\
        --image cat.jpg --runs 10 --warmup 1 --measure_power \\
        --power_out power_results_onnx.json
"""

import argparse
import json
import os
import time

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

import onnxruntime as ort

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
IMAGENET_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def preprocess_image(path: str) -> np.ndarray:
    """Matches vit_inference.py's preprocess_image exactly (DeiT/ViT default
    normalization: mean=std=0.5), so timings are comparable across runs."""
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    x = np.asarray(img, dtype=np.float32) / 255.0
    chw = ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    return chw[np.newaxis, ...].astype(np.float32)  # [1, 3, 224, 224]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to .onnx model")
    ap.add_argument("--image", default=None)
    ap.add_argument("--labels", default=None, help="Optional JSON {idx: label} for top-1 printout")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--intra_threads", type=int, default=4,
                    help="ORT intra-op threads (default 4 = all A53 cores)")
    ap.add_argument("--measure_power", action="store_true")
    ap.add_argument("--idle_duration", type=float, default=5.0)
    ap.add_argument("--power_out", default="power_results_onnx.json")
    args = ap.parse_args()

    print("=" * 60)
    print(f"  DeiT-Tiny  |  ONNX Runtime CPU EP  |  {args.model}")
    print("=" * 60)

    if args.image is None:
        if Image is None:
            raise RuntimeError("Pillow not installed and no --image given")
        import tempfile
        dummy = os.path.join(tempfile.gettempdir(), "random_input.jpg")
        Image.fromarray((np.random.rand(224, 224, 3) * 255).astype(np.uint8)).save(dummy)
        args.image = dummy
        print("  No image — using random noise for timing benchmark.")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = args.intra_threads
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    print(f"Loading {args.model} ...")
    sess = ort.InferenceSession(args.model, sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print(f"  Input: {input_name}  {sess.get_inputs()[0].shape}")

    x = preprocess_image(args.image)

    mon = None
    if args.measure_power:
        from power_monitor import PowerMonitor
        mon = PowerMonitor(verbose=True)
        print(f"\n[POWER] Measuring idle power for {args.idle_duration:.1f} s ...")
        idle = mon.measure_average(duration_s=args.idle_duration)
        p_idle = sum(idle.values())
        print(f"  P_idle = {p_idle:.1f} mW")

    print(f"\nWarming up ({args.warmup} run(s)) ...")
    for _ in range(args.warmup):
        sess.run(None, {input_name: x})

    print(f"Running {args.runs} timed run(s) ...")
    latencies_ms = []
    active_samples = []
    t_start = time.perf_counter()
    for i in range(args.runs):
        t0 = time.perf_counter()
        outputs = sess.run(None, {input_name: x})
        dt_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(dt_ms)
        if mon is not None:
            active_samples.append(mon.total_mw())
        print(f"  Run {i+1}/{args.runs}: {dt_ms:8.2f} ms")
    t_total = time.perf_counter() - t_start

    logits = outputs[0][0]
    top1 = int(np.argmax(logits))
    labels = None
    if args.labels and os.path.exists(args.labels):
        with open(args.labels) as f:
            labels = json.load(f)
    label_str = labels.get(str(top1), str(top1)) if labels else str(top1)

    print("\nAverage timing")
    print(f"  End-to-end (ORT CPU EP)      : {np.mean(latencies_ms):9.2f} ms  "
          f"(min {np.min(latencies_ms):.2f}, max {np.max(latencies_ms):.2f})")
    print(f"  Top-1 prediction             : class {top1} ({label_str})")

    result = {
        "model": args.model,
        "runs": args.runs,
        "warmup": args.warmup,
        "latency_ms": latencies_ms,
        "latency_avg_ms": float(np.mean(latencies_ms)),
        "latency_min_ms": float(np.min(latencies_ms)),
        "latency_max_ms": float(np.max(latencies_ms)),
        "top1": top1,
    }

    if mon is not None:
        p_active = float(np.mean(active_samples)) if active_samples else 0.0
        p_peak = float(np.max(active_samples)) if active_samples else 0.0
        print("\nPower Measurement")
        print(f"  P_idle   = {p_idle:8.1f} mW")
        print(f"  P_active = {p_active:8.1f} mW  (avg over {len(active_samples)} samples)")
        print(f"  P_peak   = {p_peak:8.1f} mW")
        print(f"  P_accel  = {p_active - p_idle:+8.1f} mW")
        result["power"] = {
            "p_idle_mw": p_idle,
            "p_active_mw": p_active,
            "p_peak_mw": p_peak,
        }
        with open(args.power_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n  Saved → {args.power_out}")


if __name__ == "__main__":
    main()
