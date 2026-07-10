"""
debug_logits.py — one-off diagnostic to tell apart two very different bugs
behind "every image predicts the same class":

  (a) a stuck/frozen hardware output (logits byte-identical across images
      -> PYNQ/AXI driver or cache-coherency bug), vs
  (b) real per-image logits that differ, but collapse to the same argmax
      after 12 layers of INT4 quantization error (an accuracy/calibration
      problem, not a driver bug).

Also compares the SAME image through the real FPGA path vs --cpu_only
CPU-emulation path, to check whether hardware and emulation disagree.

Usage (on the KV260, same directory as vit_inference.py):
    python3 debug_logits.py imagenette2-320/val/n01440764/ILSVRC2012_val_00009111.JPEG \
                            imagenette2-320/val/n01440764/ILSVRC2012_val_00009191.JPEG \
                            --weights_dir weights_int4 --overlay_dir .
"""
import argparse
import numpy as np

import vit_inference as vi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image1")
    ap.add_argument("image2")
    ap.add_argument("--weights_dir", default="weights_int4")
    ap.add_argument("--overlay_dir", default=".")
    args = ap.parse_args()

    weights = vi.Weights(args.weights_dir)
    model_sd = {
        "patch_embeddings.projection.weight": np.load(f"{args.weights_dir}/patch_embed_W.npy"),
        "patch_embeddings.projection.bias":   np.load(f"{args.weights_dir}/patch_embed_b.npy"),
        "position_embeddings":                np.load(f"{args.weights_dir}/pos_embed.npy"),
        "cls_token":                          np.load(f"{args.weights_dir}/cls_token.npy"),
    }

    print("=" * 70)
    print("TEST 1: hardware logits for two DIFFERENT images -- are they identical?")
    print("=" * 70)
    accel_hw = vi.GemmAccel(args.overlay_dir, force_cpu=False)
    accel_hw.preload_all_weights(args.weights_dir)

    logits1, _ = vi.run_inference(args.image1, weights, accel_hw, model_sd)
    logits2, _ = vi.run_inference(args.image2, weights, accel_hw, model_sd)

    identical = np.array_equal(logits1, logits2)
    max_abs_diff = float(np.max(np.abs(logits1 - logits2)))
    print(f"  image1 top-5: {np.argsort(logits1)[::-1][:5]}")
    print(f"  image2 top-5: {np.argsort(logits2)[::-1][:5]}")
    print(f"  logits byte-identical : {identical}")
    print(f"  max |logits1-logits2| : {max_abs_diff:.6f}")
    if identical:
        print("  => STUCK OUTPUT: hardware is returning the exact same result")
        print("     regardless of input. This is a driver/AXI/cache bug, NOT")
        print("     an accuracy/quantization problem. Do not trust any accuracy")
        print("     number until this is fixed.")
    elif max_abs_diff < 1e-3:
        print("  => Logits differ only in the noise floor -- effectively frozen.")
        print("     Still points at a hardware/driver bug (real per-image signal")
        print("     should produce much larger logit differences than this).")
    else:
        print("  => Logits genuinely differ per image. If they still share the same")
        print("     argmax, that's most likely real accuracy collapse from INT4")
        print("     quantization error compounding over 12 layers, not a bug.")

    print()
    print("=" * 70)
    print("TEST 2: hardware vs CPU-emulation on image1 -- do they agree?")
    print("=" * 70)
    accel_cpu = vi.GemmAccel(args.overlay_dir, force_cpu=True)
    accel_cpu.preload_all_weights(args.weights_dir)
    logits1_cpu, _ = vi.run_inference(args.image1, weights, accel_cpu, model_sd)

    hw_vs_cpu_diff = float(np.max(np.abs(logits1 - logits1_cpu)))
    print(f"  HARDWARE top-5     : {np.argsort(logits1)[::-1][:5]}")
    print(f"  CPU EMULATION top-5: {np.argsort(logits1_cpu)[::-1][:5]}")
    print(f"  max |hw - cpu_emulation| logits diff: {hw_vs_cpu_diff:.6f}")
    if hw_vs_cpu_diff > 1.0:
        print("  => Hardware and the CPU functional emulation of the SAME kernel math")
        print("     disagree significantly. Since the CPU emulation decodes the exact")
        print("     same packed weight/bias bytes, this strongly implicates the PYNQ")
        print("     driver / AXI path / bitstream, not the quantization scheme itself.")
    else:
        print("  => Hardware and CPU emulation agree closely -- the accelerator is")
        print("     doing the right math. Any accuracy problem is upstream of the")
        print("     driver (quantization scales, weight export, or genuine INT4")
        print("     precision loss).")


if __name__ == "__main__":
    main()
