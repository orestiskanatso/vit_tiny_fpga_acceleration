#ifndef GEMM_KERNEL_INT4_H
#define GEMM_KERNEL_INT4_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>

// =============================================================================
// ViT-Tiny GEMM Accelerator for Xilinx KV260 -- INT4 Quantized
// =============================================================================
//
// Target:  KV260 SOM (XCK26, Zynq UltraScale+ ZU5EV)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// INT4 QUANTIZATION SCHEME
// ----------------------------------------------------------------------------
//   A (activations): INT4 [-7, 7], scale_in.   A_float = A_int4 * scale_in
//   B (weights):     INT4 [-7, 7], scale_w.    B_float = B_int4 * scale_w
//   C (outputs):     INT8 [-128,127], scale_out. C_int8 = round(C_float / scale_out)
//   bias:            FP16 (ap_fixed<16,6>), in float units (not quantized).
//
//   Accumulation: C_int16 = sum_k A_int4 * B_int4  (integer, 16-bit)
//                 max value = TILE_K * 8 * 8 = 32 * 64 = 2048 < 32767 -- INT16 safe
//   Dequant:      C_float = C_int16 * scale_in * scale_w
//   Bias + act:   C_float = act(C_float + bias)
//   Requant:      C_int8  = clamp(round(C_float / scale_out), -128, 127)
//
// AXI PACKING
// ----------------------------------------------------------------------------
//   wide_t = ap_uint<128>.  INT4 data: PACK_FACTOR=32 elements per beat.
//   A, B, C: 128-bit ports on HP0/HP1/HP2/HP3 (KV260 native width).
//   bias: narrow ap_fixed<16,6>* -- loaded once per N-tile, overhead negligible.
//
// INTERFACE CONTRACT
// ----------------------------------------------------------------------------
//   N and K MUST be multiples of PACK_FACTOR=32 before calling.
//   ViT-Tiny shapes:  64->64, 192->192, 576->576, 768->768 (all mult of 32).
//   Attention M=197: caller pads to 224 = 7*32.
//
// TILE SIZES
// ----------------------------------------------------------------------------
//   TILE_M=32, TILE_N=128, TILE_K=32.
//   TILE_N doubled vs INT8 (64->128): INT4 uses half bandwidth per element,
//   so the same AXI beat budget covers twice as many N-columns.
//
//   DSP PACKING (2 INT4 elements per DSP, 16-bit guard -- identical to INT8 kernel):
//     b_lo     = sign_extend(B[k][j],   INT4->ap_int<16>)
//     b_hi     = sign_extend(B[k][j+1], INT4->ap_int<8>)
//     b_packed = (b_hi<<16) + b_lo    (arithmetic +, signed 25-bit)
//     prod     = b_packed * a          (a is ap_int<5>, sign-extended INT4)
//     Guard:   max|b_lo*a| = 8*8 = 64 << 32768 = 2^15 -> no carry past bit 15
//     Extraction (subtract-before-shift, same as INT8 kernel):
//       p_lo = (ap_int<16>)prod.range(15,0)          = b_lo * a
//       p_hi = (ap_int<16>)((prod - p_lo) >> 16)     = b_hi * a
//   Loop step j+=2 over TILE_N=128 -> 64 j-pairs/cycle.
//   M-unroll=2: 2 rows x 64 j-pairs x 2 MACs = 256 MACs/cycle.
//   DSP count: 2 DSPs/pair x 64 pairs = 128 DSPs (~10% of KV260 ~1280).
//   Peak: 256 MACs x 250 MHz = 64 GOPS (vs 32 GOPS for INT8 kernel).
//
// =============================================================================

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------
typedef ap_int<4>       data_t;    // INT4 activations (A)
typedef ap_int<4>       weight_t;  // INT4 weights (B)
typedef ap_int<16>      accum_t;   // INT16 accumulator: max = TILE_K * 8^2 = 2048
typedef ap_int<8>       out_t;     // INT8 outputs (C) -- kept INT8 for compatibility
typedef ap_fixed<16,6>  bias_t;    // FP16 bias (pre-scaled to float units)
typedef float           scale_t;   // quantization scale factor

// ---------------------------------------------------------------------------
// AXI bus width -- 128-bit, 32 INT4 elements per beat
// ---------------------------------------------------------------------------
typedef ap_uint<128> wide_t;
static const int PACK_FACTOR = 32;   // int4 elements packed per 128-bit word

// ---------------------------------------------------------------------------
// Tile sizes
// ---------------------------------------------------------------------------
#define TILE_M  32
#define TILE_N  128   // doubled vs INT8 (64): 2x bandwidth per AXI beat
#define TILE_K  32

// ---------------------------------------------------------------------------
// Maximum supported dimensions (soft bounds, no hardware impact)
// ---------------------------------------------------------------------------
#define MAX_M   256
#define MAX_N   768
#define MAX_K   768

// ---------------------------------------------------------------------------
// Loop trip count bounds (HLS reporting only)
// ---------------------------------------------------------------------------
#define MAX_TRIPS_M  ((MAX_M + TILE_M - 1) / TILE_M)   // 8
#define MAX_TRIPS_N  ((MAX_N + TILE_N - 1) / TILE_N)   // 6
#define MAX_TRIPS_K  ((MAX_K + TILE_K - 1) / TILE_K)   // 24

#define TYP_TRIPS_M  7   // ceil(197/32)
#define TYP_TRIPS_N  2   // ceil(192/128)
#define TYP_TRIPS_K  6   // ceil(192/32)

// Words per tile row for packed loads (INT4, PACK_FACTOR=32)
#define LOAD_WORDS_A  (TILE_K / PACK_FACTOR)   // 32/32 = 1
#define LOAD_WORDS_B  (TILE_N / PACK_FACTOR)   // 128/32 = 4

// Store path lane width (same as INT8 version for activate_store)
// STORE_WIDTH=8: 8 FP lanes/cycle. Must divide PACK_FACTOR=32 evenly.
#define STORE_WIDTH   8

// ---------------------------------------------------------------------------
// Weight cache (BRAM, static -- persists across kernel calls)
// ---------------------------------------------------------------------------
// Stores all of B for one layer (INT4 packed).
// Largest ViT-Tiny weight matrix: K*N = 768*192 = 147456 INT4 elements
//   = 147456/2 bytes = 73728 bytes = 4608 128-bit words.
// (Half the BRAM cost of INT8 version: was 9216 words / 32 BRAMs.)
// BRAM cost: 4608 * 16 B / 4608 B-per-36Kb = 16 BRAMs (~5.5% of KV260).
#define B_CACHE_WORDS  4608

// ---------------------------------------------------------------------------
// Top-Level Kernel Declaration
// ---------------------------------------------------------------------------
extern "C" {
void gemm_accel_int4(
    const wide_t *A,           // [M x K] INT4 activations, row-major, 32 per 128-bit word
    const wide_t *B,           // [K x N] INT4 weights -- read only when refresh_weights=1
    const bias_t *bias,        // [N]     FP16 bias vector (narrow, loaded once per N-tile)
    wide_t       *C,           // [M x N] INT8 outputs,    row-major, 16 per 128-bit word
    int M,
    int N,                     // MUST be multiple of PACK_FACTOR=32
    int K,                     // MUST be multiple of PACK_FACTOR=32
    float scale_in,            // dequant scale for A: A_float = A_int4 * scale_in
    float scale_w,             // dequant scale for B: B_float = B_int4 * scale_w
    float scale_out,           // requant scale for C: C_int8  = round(C_float / scale_out)
    int use_bias,              // 1 = add bias before activation
    int use_relu,              // 1 = ReLU activation
    int use_gelu,              // 1 = GELU activation (overrides use_relu)
    int refresh_weights        // 1 = burst-copy B from DDR into on-chip BRAM cache
);
}

// ---------------------------------------------------------------------------
// NOTE: C output uses INT8 (wide_t packing = 16 INT8 per beat) for
// compatibility with downstream kernels (layernorm_accel, attention_accel).
// The C AXI depth is therefore based on INT8 packing (PACK_FACTOR_C = 16).
// ---------------------------------------------------------------------------
#define PACK_FACTOR_C  16   // INT8 outputs: 16 per 128-bit word

#endif // GEMM_KERNEL_INT4_H
