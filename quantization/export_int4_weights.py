#!/usr/bin/env python3
"""
Export DeiT-Tiny weights as INT4-packed .bin files for the gemm_accel_int4
HLS kernel (vit_gemm/gemm_kernel_int4.{h,cpp}).

What this produces (default output dir: weights_vit/weights_int4/):

  GEMM weights (60 total = 6 per encoder layer × 12 layers):
    layer{i}_q_W.bin / layer{i}_q_bias.bin          -- query proj   [K=192, N=192]
    layer{i}_k_W.bin / layer{i}_k_bias.bin          -- key proj     [K=192, N=192]
    layer{i}_v_W.bin / layer{i}_v_bias.bin          -- value proj   [K=192, N=192]
    layer{i}_attn_out_W.bin / ..._bias.bin          -- attn output proj [K=192, N=192]
    layer{i}_fc1_W.bin / ..._bias.bin               -- MLP fc1 [K=192, N=768]
    layer{i}_fc2_W.bin / ..._bias.bin               -- MLP fc2 [K=768, N=192]

  Q/K/V are exported as three SEPARATE GEMMs, each with its own INT4 weight
  scale and its own calibrated activation output scale. Earlier this project
  quantized a concatenated [Wq;Wk;Wv] tensor with one shared scale -- since
  Q/K/V weight and activation magnitudes differ per branch, the smaller-
  magnitude branch was crushed to only a few effective INT4 levels, which
  collapsed attention scores toward uniform and produced near-random
  classifier output. Splitting into 3 calls costs 2 extra kernel invocations
  per layer (negligible next to per-call AXI/compute time) and restores each
  branch's full INT4 resolution.

  LayerNorm (26 pairs = 2 per layer × 12 + 2 final):
    layer{i}_ln_before_{gamma,beta}.bin
    layer{i}_ln_after_{gamma,beta}.bin
    final_ln_{gamma,beta}.bin
    -- encoded as ap_fixed<16,6> (Q10.6): raw_int16 = round(val * 1024), LE

  Classifier head (float32 .npy):
    classifier_W.npy      -- [1000, 192]
    classifier_bias.npy   -- [1000]

  Patch embedding (float32 .npy, for offline inference on the board):
    patch_embed_W.npy     -- [192, 3, 16, 16]  (conv projection weight)
    patch_embed_b.npy     -- [192]
    pos_embed.npy         -- [1, 197, 192]
    cls_token.npy         -- [1, 1, 192]

  manifest.json  -- per-layer GEMM metadata (scales, shapes) in the format
                    expected by vit_inference.py

Model: facebook/deit-tiny-patch16-224  (matches calibrated quantization_params_deit.h)
"""

import argparse
import json
import os
import re

import numpy as np
import torch
from transformers import AutoModelForImageClassification

PACK_FACTOR    = 32     # INT4 elements per 128-bit word (matches gemm_kernel_int4.h)
INT4_MAX       = 7      # symmetric INT4 range is [-7, 7]
BIAS_FRAC_BITS = 10     # ap_fixed<16,6> -> 10 fractional bits, so scale = 2^10 = 1024

# quantization_params_deit.h's CAL_SCALE(absmax) = absmax / 127.0, calibrated for
# INT8 (range +-127). Every *_SCALE_ACT constant in that header is therefore an
# INT8-shaped scale. When such a value is used as scale_in for an INT4 activation
# quantizer (range +-7, see quantize_int4() in vit_inference.py), the /127 scale
# under-covers the INT4 range by 127/7x: only activations within ~5.5% of their
# calibrated absmax avoid saturating, and everything else clips flat to +-7. This
# factor converts an INT8-calibrated CAL_SCALE value to the INT4-correct scale.
INT4_TO_INT8_SCALE = 127.0 / float(INT4_MAX)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_act_scales(header_path):
    """Return {MACRO_NAME: float_scale} for every CAL_SCALE(...) #define."""
    text = open(header_path, "r").read()
    pat = re.compile(r"#define\s+(\w+)\s+CAL_SCALE\(\s*([0-9.eE+-]+)f?\s*\)")
    return {name: float(num) / 127.0 for name, num in pat.findall(text)}


def find_prefix(sd):
    """Locate the '<prefix>.encoder.layer' key prefix (DeiT uses 'deit')."""
    for k in sd:
        m = re.match(r"(.*)\.encoder\.layer\.0\.attention\.attention\.query\.weight", k)
        if m:
            return m.group(1)
    raise RuntimeError("Could not locate encoder.layer.0 query weight in state_dict")


def quantize_weight_int4(W_float_out_in):
    """[out, in] float tensor -> (W_int4 [K=in, N=out], scale_w)."""
    W = W_float_out_in.detach().cpu().float().numpy()
    absmax = max(abs(float(W.min())), abs(float(W.max())))
    scale_w = absmax / float(INT4_MAX) if absmax > 0 else 1.0
    q = np.clip(np.round(W / scale_w), -INT4_MAX, INT4_MAX).astype(np.int8)
    return q.T.copy(), scale_w          # [K, N]


def pack_int4(W_int4_KN):
    """[K, N] int8 (-7..7) -> bytes, k-major / 32-col words, LSB-first nibbles."""
    K, N = W_int4_KN.shape
    assert N % PACK_FACTOR == 0, f"N={N} must be a multiple of {PACK_FACTOR}"
    nibbles = (W_int4_KN.astype(np.int16) & 0xF).astype(np.uint8)
    grp = nibbles.reshape(K, N // PACK_FACTOR, PACK_FACTOR)
    low  = grp[:, :, 0::2]
    high = grp[:, :, 1::2]
    return (low | (high << 4)).astype(np.uint8).reshape(-1).tobytes()


def encode_layernorm(param_tensor):
    """[D] float -> ap_fixed<16,6> raw int16 LE bytes."""
    v = param_tensor.detach().cpu().float().numpy()
    raw = np.clip(np.round(v * (1 << BIAS_FRAC_BITS)), -32768, 32767).astype("<i2")
    return raw.tobytes()


def encode_bias(bias_tensor):
    """[N] float -> ap_fixed<16,6> raw int16 LE bytes."""
    return encode_layernorm(bias_tensor)


def write_bin(path, data_bytes):
    with open(path, "wb") as f:
        f.write(data_bytes)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="facebook/deit-tiny-patch16-224")
    ap.add_argument("--header",     default=os.path.join(
                        here, "..", "vit_gemm", "quantization_params_deit.h"))
    ap.add_argument("--out_dir",    default=os.path.join(here, "weights_int4"))
    ap.add_argument("--num_layers", type=int, default=12)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loading scales from {os.path.abspath(args.header)}")
    S = parse_act_scales(args.header)

    print(f"Loading model: {args.model_name}")
    model = AutoModelForImageClassification.from_pretrained(args.model_name)
    model.eval()
    sd = model.state_dict()
    pfx = find_prefix(sd)
    print(f"  encoder prefix: '{pfx}'")

    manifest = {
        "model": args.model_name,
        "scale_source": "quantization_params_deit.h (INT8 /127 activation scales)",
        "weight_quant": "INT4 symmetric, scale_w = absmax/7, clamp(-7,7), per-branch for Q/K/V",
        "bias_format":  "ap_fixed<16,6> raw int16 little-endian (frac_bits=10)",
        "pack_factor":  PACK_FACTOR,
        "layers": [],
    }

    # -----------------------------------------------------------------------
    # 1. Per-encoder-layer GEMMs + LayerNorm
    # -----------------------------------------------------------------------
    for i in range(args.num_layers):
        base = f"{pfx}.encoder.layer.{i}."
        L    = f"DEIT_LAYER{i}_"

        def W(suffix): return sd[base + suffix + ".weight"]
        def B(suffix): return sd[base + suffix + ".bias"]

        # Activation scales from calibration header. The header stores INT8-shaped
        # scales (absmax/127); the *_ctx/*_before/*_after values below all feed an
        # INT4 activation quantizer (scale_in), so they need the INT4_TO_INT8_SCALE
        # correction (see comment at top of file). scale_out values feed the INT8
        # output requantizer and are used as-is.
        s_ln_before = S[L + "LN_BEFORE_SCALE_ACT"] * INT4_TO_INT8_SCALE
        # Attention context (input to attention.output.dense) has no direct
        # calibration hook. quantization_params_deit.h documents the approved
        # approximation: use this layer's own ATTN_OUT_SCALE_ACT (the dense
        # layer's post-projection output range) as a proxy for its input
        # range. VALUE_SCALE_ACT was used previously by mistake -- V's
        # per-head value distribution is a different quantity than the
        # post-softmax weighted context, so it systematically mis-scaled
        # every attn_out GEMM's input quantization.
        s_attn_ctx  = S[L + "ATTN_OUT_SCALE_ACT"] * INT4_TO_INT8_SCALE
        s_attn_out  = S[L + "ATTN_OUT_SCALE_ACT"]
        s_ln_after  = S[L + "LN_AFTER_SCALE_ACT"] * INT4_TO_INT8_SCALE
        s_fc1_out   = S[L + "INTERMEDIATE_SCALE_ACT"]
        s_fc2_out   = S[L + "OUTPUT_SCALE_ACT"]

        gemms = {}

        # --- Q, K, V (three separate GEMMs) ---
        # Each branch gets its own INT4 weight scale (absmax/7 over that
        # branch's weight matrix only) and its own calibrated output
        # activation scale. A single shared scale across the concatenated
        # [Wq;Wk;Wv] tensor let whichever branch had the largest magnitude
        # dominate the INT4 range, crushing the other branches to a handful
        # of effective levels -- this collapsed attention scores toward
        # uniform and was the main cause of near-random classifier output.
        for branch, hf_name, out_scale_key in [
            ("q", "query", "QUERY_SCALE_ACT"),
            ("k", "key",   "KEY_SCALE_ACT"),
            ("v", "value", "VALUE_SCALE_ACT"),
        ]:
            W_b, sw_b = quantize_weight_int4(W(f"attention.attention.{hf_name}"))  # [K=192, N=192]
            K_b, N_b = W_b.shape
            write_bin(os.path.join(args.out_dir, f"layer{i}_{branch}_W.bin"), pack_int4(W_b))
            write_bin(os.path.join(args.out_dir, f"layer{i}_{branch}_bias.bin"),
                      encode_bias(B(f"attention.attention.{hf_name}")))
            # FP32 copies too -- for the mixed-precision ablation study only
            # (which GEMMs actually drive the accuracy loss). Not used by the
            # default INT4 encoder_layer() path.
            np.save(os.path.join(args.out_dir, f"layer{i}_{branch}_W_fp32.npy"),
                    W(f"attention.attention.{hf_name}").detach().cpu().float().numpy())
            np.save(os.path.join(args.out_dir, f"layer{i}_{branch}_bias_fp32.npy"),
                    B(f"attention.attention.{hf_name}").detach().cpu().float().numpy())
            gemms[branch] = dict(N=N_b, N_pad=N_b, K_pad=K_b,
                                 scale_in=s_ln_before, scale_w=sw_b,
                                 scale_out=S[L + out_scale_key])
            print(f"  L{i} {branch:9s} [K={K_b},N={N_b}]  sw={sw_b:.6f}")

        # --- Attention output projection ---
        # Run in FP32 on the PS instead of through the INT4 kernel. This GEMM's
        # activation scale (s_attn_ctx) has no real calibration hook -- it reuses
        # this layer's own ATTN_OUT_SCALE_ACT (an output-range proxy for an
        # unrelated input tensor, see below) -- so it carries more quantization
        # error than the other 5 GEMMs/layer, which all have properly calibrated
        # scales. attn_out is a small matmul (K=N=192) so computing it in FP32 on
        # the A53 is cheap, and it removes that error source entirely instead of
        # trying to shrink it. The INT4 weight/bias are still exported below so
        # the INT4 path remains available (e.g. to A/B against this FP32 path).
        np.save(os.path.join(args.out_dir, f"layer{i}_attn_out_W_fp32.npy"),
                W("attention.output.dense").detach().cpu().float().numpy())
        np.save(os.path.join(args.out_dir, f"layer{i}_attn_out_bias_fp32.npy"),
                B("attention.output.dense").detach().cpu().float().numpy())

        W_ao, sw_ao = quantize_weight_int4(W("attention.output.dense"))  # [K=192, N=192]
        K_ao, N_ao = W_ao.shape
        write_bin(os.path.join(args.out_dir, f"layer{i}_attn_out_W.bin"), pack_int4(W_ao))
        write_bin(os.path.join(args.out_dir, f"layer{i}_attn_out_bias.bin"),
                  encode_bias(B("attention.output.dense")))
        gemms["attn_out"] = dict(N=N_ao, N_pad=N_ao, K_pad=K_ao,
                                 scale_in=s_attn_ctx, scale_w=sw_ao, scale_out=s_attn_out,
                                 scale_in_note="proxy: this layer's own ATTN_OUT_SCALE_ACT "
                                               "(attn context uncalibrated; header-documented "
                                               "approximation)",
                                 precision="fp32_ps",
                                 precision_note="run in FP32 on PS by default (see "
                                                 "vit_inference.py encoder_layer) -- INT4 weights "
                                                 "above kept as a fallback/comparison path")
        print(f"  L{i} attn_out  [K={K_ao},N={N_ao}]  sw={sw_ao:.6f}  (FP32-on-PS by default)")

        # --- MLP fc1 (GELU) ---
        W_f1, sw_f1 = quantize_weight_int4(W("intermediate.dense"))   # [K=192, N=768]
        K_f1, N_f1 = W_f1.shape
        write_bin(os.path.join(args.out_dir, f"layer{i}_fc1_W.bin"), pack_int4(W_f1))
        write_bin(os.path.join(args.out_dir, f"layer{i}_fc1_bias.bin"),
                  encode_bias(B("intermediate.dense")))
        np.save(os.path.join(args.out_dir, f"layer{i}_fc1_W_fp32.npy"),
                W("intermediate.dense").detach().cpu().float().numpy())
        np.save(os.path.join(args.out_dir, f"layer{i}_fc1_bias_fp32.npy"),
                B("intermediate.dense").detach().cpu().float().numpy())
        gemms["fc1"] = dict(N=N_f1, N_pad=N_f1, K_pad=K_f1,
                            scale_in=s_ln_after, scale_w=sw_f1, scale_out=s_fc1_out)
        print(f"  L{i} fc1       [K={K_f1},N={N_f1}]  sw={sw_f1:.6f}")

        # --- MLP fc2 ---
        W_f2, sw_f2 = quantize_weight_int4(W("output.dense"))         # [K=768, N=192]
        K_f2, N_f2 = W_f2.shape
        write_bin(os.path.join(args.out_dir, f"layer{i}_fc2_W.bin"), pack_int4(W_f2))
        write_bin(os.path.join(args.out_dir, f"layer{i}_fc2_bias.bin"),
                  encode_bias(B("output.dense")))
        np.save(os.path.join(args.out_dir, f"layer{i}_fc2_W_fp32.npy"),
                W("output.dense").detach().cpu().float().numpy())
        np.save(os.path.join(args.out_dir, f"layer{i}_fc2_bias_fp32.npy"),
                B("output.dense").detach().cpu().float().numpy())
        # s_fc1_out is fc1's INT8-shaped scale_out (correct for dequantizing fc1's
        # INT8 output); fc2 re-quantizes that same dequantized activation to INT4,
        # so it needs the INT4_TO_INT8_SCALE correction here, same as the scale_in
        # values above.
        gemms["fc2"] = dict(N=N_f2, N_pad=N_f2, K_pad=K_f2,
                            scale_in=s_fc1_out * INT4_TO_INT8_SCALE,
                            scale_w=sw_f2, scale_out=s_fc2_out)
        print(f"  L{i} fc2       [K={K_f2},N={N_f2}]  sw={sw_f2:.6f}")

        manifest["layers"].append({"gemms": gemms})

        # --- LayerNorm params ---
        emb = f"{pfx}.encoder.layer.{i}."
        for tag, w_key, b_key in [
            ("ln_before", "layernorm_before.weight", "layernorm_before.bias"),
            ("ln_after",  "layernorm_after.weight",  "layernorm_after.bias"),
        ]:
            write_bin(os.path.join(args.out_dir, f"layer{i}_{tag}_gamma.bin"),
                      encode_layernorm(sd[emb + w_key]))
            write_bin(os.path.join(args.out_dir, f"layer{i}_{tag}_beta.bin"),
                      encode_layernorm(sd[emb + b_key]))

    print(f"\n  LayerNorm params written for all {args.num_layers} layers.")

    # -----------------------------------------------------------------------
    # 2. Final LayerNorm
    # -----------------------------------------------------------------------
    fn_key = f"{pfx}.layernorm"
    write_bin(os.path.join(args.out_dir, "final_ln_gamma.bin"),
              encode_layernorm(sd[fn_key + ".weight"]))
    write_bin(os.path.join(args.out_dir, "final_ln_beta.bin"),
              encode_layernorm(sd[fn_key + ".bias"]))
    print("  Final LayerNorm written.")

    # -----------------------------------------------------------------------
    # 3. Classifier head (float32 npy)
    # -----------------------------------------------------------------------
    np.save(os.path.join(args.out_dir, "classifier_W.npy"),
            sd["classifier.weight"].detach().cpu().float().numpy())
    np.save(os.path.join(args.out_dir, "classifier_bias.npy"),
            sd["classifier.bias"].detach().cpu().float().numpy())
    print("  Classifier weights written (float32 .npy).")

    # -----------------------------------------------------------------------
    # 4. Patch embedding (float32 npy) for offline inference on the board
    # -----------------------------------------------------------------------
    emb_pfx = f"{pfx}.embeddings"
    np.save(os.path.join(args.out_dir, "patch_embed_W.npy"),
            sd[f"{emb_pfx}.patch_embeddings.projection.weight"].detach().cpu().float().numpy())
    np.save(os.path.join(args.out_dir, "patch_embed_b.npy"),
            sd[f"{emb_pfx}.patch_embeddings.projection.bias"].detach().cpu().float().numpy())
    np.save(os.path.join(args.out_dir, "pos_embed.npy"),
            sd[f"{emb_pfx}.position_embeddings"].detach().cpu().float().numpy())
    np.save(os.path.join(args.out_dir, "cls_token.npy"),
            sd[f"{emb_pfx}.cls_token"].detach().cpu().float().numpy())
    print("  Patch embedding weights written (float32 .npy).")

    # -----------------------------------------------------------------------
    # 5. Manifest
    # -----------------------------------------------------------------------
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    total_gemm = args.num_layers * 6
    print(f"\nDone: {total_gemm} GEMM weight sets exported to {os.path.abspath(args.out_dir)}")
    print(f"Manifest: {os.path.join(args.out_dir, 'manifest.json')}")


if __name__ == "__main__":
    main()
