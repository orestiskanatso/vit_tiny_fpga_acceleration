"""
debug_apctrl.py — check whether the AP_START/AP_DONE handshake is actually
gating on real hardware completion, or whether the poll loop in
GemmAccel.run() is exiting immediately on a stale ap_done/ap_idle bit that
was never cleared.

Prints the raw 0x00 control register:
  - right after loading the overlay (before any call)
  - immediately after writing AP_START=1 for each of several calls
  - the number of poll iterations spent waiting for AP_DONE each call

A textbook-correct core should show ap_idle=1 before the first start,
ap_done=0 immediately after each fresh AP_START write (it only becomes 1
once the NEW computation finishes), and a poll count that's small but
nonzero (real work takes some polling iterations, not literally 0 or 1).

Usage (on the KV260, same directory as vit_inference.py):
    python3 debug_apctrl.py --weights_dir weights_int4 --overlay_dir .
"""
import argparse
import time

import numpy as np

import vit_inference as vi


def decode_ctrl(v: int) -> str:
    return (f"0x{v:02x}  (ap_start={v & 0x1}, ap_done={(v >> 1) & 0x1}, "
            f"ap_idle={(v >> 2) & 0x1}, ap_ready={(v >> 3) & 0x1}, "
            f"auto_restart={(v >> 7) & 0x1})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights_dir", default="weights_int4")
    ap.add_argument("--overlay_dir", default=".")
    ap.add_argument("--n_calls", type=int, default=4)
    args = ap.parse_args()

    accel = vi.GemmAccel(args.overlay_dir, force_cpu=False)
    accel.preload_all_weights(args.weights_dir)
    ip = accel.ip

    print(f"Control reg right after overlay load: {decode_ctrl(ip.read(0x00))}")
    print()

    weights = vi.Weights(args.weights_dir)
    g = weights.layer(0)["gemms"]["q"]
    M_pad, K_pad, N_pad = 224, g["K_pad"], g["N_pad"]

    for call_idx in range(args.n_calls):
        rng = np.random.default_rng(call_idx)
        A = rng.integers(-7, 8, size=(M_pad, K_pad)).astype(np.int8)
        A_packed = vi.pack_int4(A)

        # Replicate GemmAccel.run()'s register setup manually so we can
        # inspect ap_ctrl at each step instead of just calling accel.run().
        n_a = len(A_packed)
        accel.buf_A[:n_a] = A_packed
        accel.buf_A.flush()
        buf_B, buf_bias = accel._preloaded["layer0_q"]

        accel._write_addr(0x10, accel.buf_A.physical_address)
        accel._write_addr(0x1c, buf_B.physical_address)
        accel._write_addr(0x28, buf_bias.physical_address)
        accel._write_addr(0x34, accel.buf_C.physical_address)
        ip.write(0x40, M_pad); ip.write(0x48, N_pad); ip.write(0x50, K_pad)
        ip.write(0x58, vi.float_to_bits(g["scale_in"]))
        ip.write(0x60, vi.float_to_bits(g["scale_w"]))
        ip.write(0x68, vi.float_to_bits(g["scale_out"]))
        ip.write(0x70, 1); ip.write(0x78, 0); ip.write(0x80, 0)
        refresh = 1 if call_idx == 0 else 0   # <-- only refresh B_cache on the FIRST call
        ip.write(0x88, refresh)
        print(f"  (refresh_weights = {refresh})")

        print(f"--- call {call_idx} ---")
        print(f"  ctrl BEFORE ap_start write : {decode_ctrl(ip.read(0x00))}")

        t0 = time.perf_counter()
        ip.write(0x00, 0)  # force a real 0->1 edge on the next write
        ip.write(0x00, 1)  # AP_START
        print(f"  ctrl RIGHT AFTER ap_start write: {decode_ctrl(ip.read(0x00))}")

        poll_count = 0
        while not (ip.read(0x00) & 0x2):
            poll_count += 1
            if poll_count > 20_000_000:
                print("  !! poll loop exceeded 20M iterations, breaking to avoid hang")
                break
        elapsed_ms = (time.perf_counter() - t0) * 1000

        print(f"  ctrl AFTER ap_done seen    : {decode_ctrl(ip.read(0x00))}")
        ip.write(0x00, 0)  # clear ap_start / consume ap_done for the next call
        print(f"  ctrl AFTER explicit clear  : {decode_ctrl(ip.read(0x00))}")
        print(f"  poll iterations: {poll_count}   elapsed: {elapsed_ms:.3f} ms")

        accel.buf_C.invalidate()
        out = accel.buf_C[:M_pad * N_pad].view(np.int8).reshape(M_pad, N_pad).copy()
        print(f"  out[0,:6] = {out[0, :6].tolist()}")
        print()

    print("Interpretation:")
    print("  - poll_count near 0 (e.g. <5) on calls AFTER the first -> ap_done was")
    print("    already set before we even wrote ap_start; the loop isn't waiting for")
    print("    real work, it's exiting instantly on a stale done bit. This means the")
    print("    core plausibly never re-executes past the first call.")
    print("  - poll_count similar in magnitude across all calls, and 'ctrl BEFORE")
    print("    ap_start write' shows ap_done=0/ap_idle=1 each time -> the handshake")
    print("    itself is textbook-correct, and the bug is elsewhere (DMA/AXI write")
    print("    of C not landing in DRAM, or a coherency issue on that specific")
    print("    memory path outside what register-level inspection can show).")


if __name__ == "__main__":
    main()
