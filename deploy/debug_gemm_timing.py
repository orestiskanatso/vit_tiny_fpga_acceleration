"""
debug_gemm_timing.py — isolate the stuck-output bug to a single gemm_accel_int4
register/AXI call, bypassing the whole 12-layer pipeline.

Calls accel.run() 5 times back-to-back on the SAME pre-loaded weight buffer
(layer0_q) but with DIFFERENT random activation data each time, and reports
per-call latency + a checksum of the output.

Two distinct failure signatures to look for:
  1. Calls 2-5 return almost instantly (much faster than call 1) AND produce
     the exact same output as call 1 despite different input
     -> the accelerator is NOT actually re-running: the AP_DONE poll loop is
        returning immediately on a stale/already-set done bit (or auto_restart
        is free-running and ignoring the new AP_START), so software is just
        reading back call 1's leftover output every time.
  2. Calls 2-5 take similar time to call 1 (so the core really is executing)
     BUT still produce the same/wrong output regardless of input
     -> the core is genuinely re-running each time, so the bug is more likely
        in address/pointer register writes not taking effect (A/B/bias/C
        pointer registers), not a done-bit/handshake issue.

Usage (on the KV260, same directory as vit_inference.py):
    python3 debug_gemm_timing.py --weights_dir weights_int4 --overlay_dir .
"""
import argparse
import hashlib
import time

import numpy as np

import vit_inference as vi


def checksum(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights_dir", default="weights_int4")
    ap.add_argument("--overlay_dir", default=".")
    ap.add_argument("--n_calls", type=int, default=5)
    args = ap.parse_args()

    accel = vi.GemmAccel(args.overlay_dir, force_cpu=False)
    accel.preload_all_weights(args.weights_dir)

    weights = vi.Weights(args.weights_dir)
    g = weights.layer(0)["gemms"]["q"]
    M_pad, K_pad, N_pad = 224, g["K_pad"], g["N_pad"]

    print(f"Calling gemm_accel_int4 directly {args.n_calls}x on layer0_q "
          f"(M_pad={M_pad}, K_pad={K_pad}, N_pad={N_pad}) with fresh random "
          f"activations each call ...")
    print()
    print(f"{'call':>4}  {'elapsed_ms':>10}  {'output_md5':>14}  {'out[0,:6]'}")

    prev_sum = None
    for call_idx in range(args.n_calls):
        rng = np.random.default_rng(call_idx)
        A = rng.integers(-7, 8, size=(M_pad, K_pad)).astype(np.int8)
        A_packed = vi.pack_int4(A)

        t0 = time.perf_counter()
        out = accel.run(
            A_packed, M_pad, N_pad, K_pad,
            g["scale_in"], g["scale_w"], g["scale_out"],
            use_bias=1, use_relu=0, use_gelu=0, b_key="layer0_q",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        cs = checksum(out)
        same_as_prev = (cs == prev_sum)
        flag = "  <-- SAME AS PREVIOUS CALL'S OUTPUT" if same_as_prev and call_idx > 0 else ""
        print(f"{call_idx:>4}  {elapsed_ms:>10.3f}  {cs:>14}  {out[0, :6].tolist()}{flag}")
        prev_sum = cs

    print()
    print("Interpretation:")
    print("  - If elapsed_ms drops sharply after call 0 (e.g. 10x+ faster) AND")
    print("    outputs are identical across calls -> AP_DONE/auto_restart handshake")
    print("    bug: the poll loop is returning without the core re-running.")
    print("  - If elapsed_ms stays roughly constant across calls but outputs are")
    print("    still identical/wrong -> address/pointer register write bug (A/B/")
    print("    bias/C pointers not actually updating between calls).")
    print("  - If outputs differ per call as expected -> this isolated GEMM call")
    print("    works correctly; the bug is elsewhere in the 12-layer pipeline")
    print("    (e.g. b_key/buffer reuse logic across the 72 different GEMMs).")


if __name__ == "__main__":
    main()
