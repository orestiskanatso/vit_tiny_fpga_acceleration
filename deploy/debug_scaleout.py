"""
debug_scaleout.py — isolate whether the stuck-output bug is on the INPUT side
(A not actually reaching the accelerator) or the OUTPUT side (buf_C.invalidate()
not actually pulling fresh DRAM content back into Python).

Holds A and B/bias completely FIXED across calls and only changes scale_out
(a pure requantization-math register -- it never touches the A/B DMA read
path at all, only how activate_store_tile_C() in gemm_kernel_int4.cpp scales
before writing to C). If the output still doesn't change, the bug is on the
C readback side, not the A input side.

Usage (on the KV260, same directory as vit_inference.py):
    python3 debug_scaleout.py --weights_dir weights_int4 --overlay_dir .
"""
import argparse
import hashlib

import numpy as np

import vit_inference as vi


def checksum(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights_dir", default="weights_int4")
    ap.add_argument("--overlay_dir", default=".")
    args = ap.parse_args()

    accel = vi.GemmAccel(args.overlay_dir, force_cpu=False)
    accel.preload_all_weights(args.weights_dir)

    weights = vi.Weights(args.weights_dir)
    g = weights.layer(0)["gemms"]["q"]
    M_pad, K_pad, N_pad = 224, g["K_pad"], g["N_pad"]

    rng = np.random.default_rng(0)
    A = rng.integers(-7, 8, size=(M_pad, K_pad)).astype(np.int8)
    A_packed = vi.pack_int4(A)

    # Deliberately try wildly different scale_out values -- pure output-side
    # math, doesn't touch A/B DMA reads at all.
    scale_outs = [g["scale_out"], g["scale_out"] * 4.0, g["scale_out"] * 0.1]

    print(f"Fixed A and B (layer0_q), varying ONLY scale_out:")
    print(f"{'scale_out':>12}  {'output_md5':>14}  {'out[0,:6]'}")

    prev_cs = None
    for so in scale_outs:
        out = accel.run(
            A_packed, M_pad, N_pad, K_pad,
            g["scale_in"], g["scale_w"], so,
            use_bias=1, use_relu=0, use_gelu=0, b_key="layer0_q",
        )
        cs = checksum(out)
        flag = "  <-- SAME AS PREVIOUS" if cs == prev_cs else ""
        print(f"{so:>12.6f}  {cs:>14}  {out[0, :6].tolist()}{flag}")
        prev_cs = cs

    print()
    print("Interpretation:")
    print("  - If output DOES change with scale_out (as expected, since a 4x or")
    print("    0.1x rescale of the same underlying accumulator must change the")
    print("    requantized INT8 values) -> the C write/readback path is fine,")
    print("    which means the earlier frozen-output bug IS on the A input side")
    print("    (A writes/flush not actually reaching the accelerator's DMA read).")
    print("  - If output does NOT change even though scale_out varies by 40x ")
    print("    -> the accelerator's output write, OR Python's buf_C.invalidate()")
    print("    readback, is stuck -- the bug is on the OUTPUT side, not input.")


if __name__ == "__main__":
    main()
