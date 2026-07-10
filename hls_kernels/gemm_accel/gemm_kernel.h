#ifndef GEMM_KERNEL_H
#define GEMM_KERNEL_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>

// =============================================================================
// ViT-Tiny GEMM Accelerator for Xilinx KV260 -- INT8 Quantized
// =============================================================================
//
// Target:  KV260 SOM (XCK26, Zynq UltraScale+ ZU5EV)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// INT8 QUANTIZATION SCHEME
// ----------------------------------------------------------------------------
//   A (activations): INT8, quantized with scale_in.   A_float = A_int * scale_in
//   B (weights):     INT8, quantized with scale_w.    B_float = B_int * scale_w
//   C (outputs):     INT8, quantized with scale_out.  C_int   = round(C_float / scale_out)
//   bias:            FP16 (ap_fixed<16,6>), in float units (not quantized).
//
//   Accumulation: C_int32 = sum_k A_int * B_int  (integer, 32-bit)
//   Dequant:      C_float = C_int32 * scale_in * scale_w
//   Bias + act:   C_float = act(C_float + bias)
//   Requant:      C_int8  = clamp(round(C_float / scale_out), -128, 127)
//
// AXI PACKING
// ----------------------------------------------------------------------------
//   wide_t = ap_uint<128>.  INT8 data: PACK_FACTOR=16 elements per beat.
//   A, B, C: 128-bit ports on HP0/HP1/HP2/HP3 (KV260 native width).
//   bias: narrow ap_fixed<16,6>* -- loaded once per N-tile, overhead negligible.
//
// INTERFACE CONTRACT
// ----------------------------------------------------------------------------
//   N and K MUST be multiples of PACK_FACTOR=16 before calling.
//   ViT-Tiny shapes (N,K in {64,192,576,768}): all divisible by 16.
//   Attention shapes (197): caller pads to 208 = 13*16.
//
// TILE SIZES
// ----------------------------------------------------------------------------
//   TILE_M=32, TILE_N=64, TILE_K=32.  All multiples of PACK_FACTOR=16.
//   DSP PACKING + M-UNROLL: compute_tile processes 2 output rows per cycle
//   (M step=2).  Adjacent N-columns (j, j+1) are packed into one 25×9
//   DSP multiply per row per j-pair (16-bit guard spacing).
//   Per cycle: 2 rows × 32 j-pairs × 2 MACs/pair = 128 MACs.
//   DSP count: 2 DSPs per j-pair × 32 j-pairs = 64 DSPs (~5% of KV260).
//   Peak: 128 MACs × 250 MHz = 32 GOPS.
//
// =============================================================================

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------
typedef ap_int<8>       data_t;    // INT8 activations (A, C)
typedef ap_int<8>       weight_t;  // INT8 weights (B)
typedef ap_int<32>      accum_t;   // INT32 accumulator: holds TILE_K * 127^2 = 516128
typedef ap_fixed<16,6>  bias_t;    // FP16 bias (pre-scaled to float units)
typedef float           scale_t;   // quantization scale factor

// ---------------------------------------------------------------------------
// AXI bus width -- 128-bit, 16 INT8 elements per beat
// ---------------------------------------------------------------------------
typedef ap_uint<128> wide_t;
static const int PACK_FACTOR = 16;   // int8 elements packed per 128-bit word

// ---------------------------------------------------------------------------
// Tile sizes (unchanged -- all are multiples of PACK_FACTOR=16)
// ---------------------------------------------------------------------------
#define TILE_M  32
#define TILE_N  64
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
#define MAX_TRIPS_N  ((MAX_N + TILE_N - 1) / TILE_N)   // 12
#define MAX_TRIPS_K  ((MAX_K + TILE_K - 1) / TILE_K)   // 24

#define TYP_TRIPS_M  7   // ceil(197/32)
#define TYP_TRIPS_N  3   // ceil(192/64) -- typical is attn/fc1 inner dim
#define TYP_TRIPS_K  6   // ceil(192/32)

// Words per tile row for packed loads
#define LOAD_WORDS_A  (TILE_K / PACK_FACTOR)   // 32/16 = 2
#define LOAD_WORDS_B  (TILE_N / PACK_FACTOR)   // 64/16 = 4

// activate_store lane width: elements processed per pipeline cycle.
// 8× reduces store latency ~8× vs scalar (2210 → ~276 cycles/MN-tile).
// DSP cost: ~58 FP DSPs × 8 = ~464 DSPs (~36% of KV260's ~1280); compute
// uses ~64 DSPs, total stays well within budget.
// Must divide PACK_FACTOR=16 evenly: valid values are 1, 2, 4, 8, 16.
#define STORE_WIDTH   8

// ---------------------------------------------------------------------------
// Weight cache (BRAM, static -- persists across kernel calls)
// ---------------------------------------------------------------------------
// Stores all of B for one layer.  Sized to the largest ViT-Tiny weight matrix:
//   fc1/fc2: K*N = 768*192 = 147456 bytes → 9216 128-bit words (144 KB).
// All other shapes (QKV 192*576, attn-out 192*192) also fit within this limit.
// BRAM cost: 9216 × 16 B / 4608 B-per-36Kb-BRAM = 32 BRAMs (~11% of KV260).
#define B_CACHE_WORDS  9216

// ---------------------------------------------------------------------------
// Top-Level Kernel Declaration
// ---------------------------------------------------------------------------
extern "C" {
void gemm_accel(
    const wide_t *A,           // [M x K] INT8 activations, row-major, 16 per 128-bit word
    const wide_t *B,           // [K x N] INT8 weights — read only when refresh_weights=1
    const bias_t *bias,        // [N]     FP16 bias vector (narrow, loaded once per N-tile)
    wide_t       *C,           // [M x N] INT8 outputs,    row-major, 16 per 128-bit word
    int M,
    int N,                     // MUST be multiple of PACK_FACTOR=16
    int K,                     // MUST be multiple of PACK_FACTOR=16
    float scale_in,            // dequant scale for A: A_float = A_int * scale_in
    float scale_w,             // dequant scale for B: B_float = B_int * scale_w
    float scale_out,           // requant scale for C: C_int   = round(C_float / scale_out)
    int use_bias,              // 1 = add bias before activation
    int use_relu,              // 1 = ReLU activation
    int use_gelu,              // 1 = GELU activation (overrides use_relu)
    int refresh_weights        // 1 = burst-copy B from DDR into on-chip BRAM cache
);
}

#endif // GEMM_KERNEL_H
