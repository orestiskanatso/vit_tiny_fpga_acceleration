#ifndef LAYERNORM_KERNEL_H
#define LAYERNORM_KERNEL_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>

// =============================================================================
// ViT-Tiny LayerNorm Accelerator for Xilinx KV260 -- INT8 Quantized
// =============================================================================
//
// Target:  KV260 SOM (XCK26, Zynq UltraScale+ ZU5EV)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// INT8 QUANTIZATION SCHEME
// ----------------------------------------------------------------------------
//   Input  X:  INT8, quantized by scale_in.  X_float = X_int * scale_in
//   Output Y:  INT8, quantized by scale_out. Y_int   = round(Y_float / scale_out)
//   gamma/beta: FP16 (ap_fixed<16,6>), in float units.
//
//   SCALE CANCELLATION IN NORMALIZATION:
//     mean(X_float) = scale_in * mean(X_int)
//     std (X_float) = scale_in * std (X_int)
//     normalized  = (X_float - mean) / std = (X_int - mean_int) / std_int
//     => scale_in cancels completely. No dequant needed for mean/var pass.
//
//   COMPUTATION FLOW (per row):
//     1. Load X_int (INT8), accumulate sum in INT32
//     2. mean_int  = sum_int / D    (ap_fixed arithmetic)
//     3. variance in INT32:  sum((X_int - mean_int)^2) / D
//     4. invstd   = 1 / sqrt(var_int + eps)  (float, one call per row)
//     5. Y_float  = (X_int - mean_int) * invstd * gamma[d] + beta[d]
//     6. Y_int8   = clamp(round(Y_float / scale_out), -128, 127)
//
// AXI PACKING
// ----------------------------------------------------------------------------
//   ln_wide_t = ap_uint<128>.  INT8 data: LN_PACK_FACTOR=16 elements per beat.
//   X, Y: 128-bit ports.
//   gamma, beta: narrow ap_fixed<16,6>* (loaded once per kernel call).
//
// INTERFACE CONTRACT
// ----------------------------------------------------------------------------
//   D must be a multiple of LN_PACK_FACTOR=16.  ViT-Tiny D=192 = 12*16. ✓
//
// =============================================================================

// AXI bus: 128-bit, 16 INT8 elements per beat
typedef ap_uint<128> ln_wide_t;
static const int LN_PACK_FACTOR = 16;   // int8 elements per 128-bit word

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------
typedef ap_int<8>       ln_data_t;     // INT8 activations (X, Y)
typedef ap_fixed<16,6>  ln_affine_t;   // FP16 gamma, beta
typedef ap_int<32>      ln_accum_t;    // INT32 accumulator for sum and sum-of-squares
typedef ap_fixed<32,20> ln_stat_t;     // mean/var after division (needs fractional bits)
typedef float           ln_invstd_t;   // 1/sqrt(var+eps) in float

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
#define LN_D_MAX  256   // >= 192 (ViT-Tiny embed_dim), next power-of-2
#define LN_PE_D   16    // parallel reduction lanes; D=192 / 16 = 12 strides, zero tail

#define LN_MAX_M  256   // >= 197 (ViT-Tiny seq_len)
#define LN_TYP_M  197

// ---------------------------------------------------------------------------
// Top-Level Kernel Declaration
// ---------------------------------------------------------------------------
extern "C" {
void layernorm_accel(
    const ln_wide_t   *X,        // [M x D] INT8 input,  row-major, 16 per 128-bit word
    const ln_affine_t *gamma,    // [D]     FP16 scale   (narrow, loaded once per call)
    const ln_affine_t *beta,     // [D]     FP16 shift   (narrow, loaded once per call)
    ln_wide_t         *Y,        // [M x D] INT8 output, row-major, 16 per 128-bit word
    int    M,                    // number of rows (e.g. 197)
    int    D,                    // embedding dim (MUST be multiple of LN_PACK_FACTOR=16)
    float  eps,                  // numerical stability (typical 1e-5)
    float  scale_out             // requant scale: Y_int = round(Y_float / scale_out)
);
}

#endif // LAYERNORM_KERNEL_H
