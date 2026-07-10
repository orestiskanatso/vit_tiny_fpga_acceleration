#ifndef ATTENTION_KERNEL_H
#define ATTENTION_KERNEL_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>

// =============================================================================
// ViT-Tiny Multi-Head Attention Accelerator for Xilinx KV260 -- INT8 Quantized
// =============================================================================
//
// Target:  KV260 SOM (XCK26, Zynq UltraScale+ ZU5EV)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// INT8 QUANTIZATION SCHEME
// ----------------------------------------------------------------------------
//   Q, K, V, O: INT8, each with its own quantization scale.
//   scale_qk   = scale_q * scale_k / sqrt(HEAD_DIM)
//                Absorbs Q/K dequant AND the attention scale factor.
//                S_float = S_int32 * scale_qk  (where S_int32 = Q_int . K_int)
//   scale_v    = dequant scale for V:  V_float = V_int * scale_v
//   scale_out  = requant scale for O:  O_int   = round(O_float / scale_out)
//
//   SOFTMAX: remains in fixed-point/float (attn_score_t, attn_prob_t).
//            scale_qk converts the integer dot product to the float score space.
//
//   OUTPUT: O_float = sum_j P[h][j] * V_float[h][j][d]
//                   = sum_j P[h][j] * V_int[h][j][d] * scale_v
//           O_int8  = round(O_float / scale_out)
//                   = round(O_accum * (scale_v / scale_out))
//           where O_accum = sum_j P[h][j] * V_int[h][j][d] (accumulated in attn_out_t)
//
// MEMORY LAYOUT (unchanged from FP16)
// ----------------------------------------------------------------------------
//   Q, K, V, O: [N_HEADS][M][HEAD_DIM], head-major, row-major within head.
//   Packed 16 INT8 per 128-bit AXI beat along HEAD_DIM.
//   HEAD_DIM=64 -> 4 wide_t words per row per head.
//
// PARALLELISM (unchanged)
// ----------------------------------------------------------------------------
//   N_HEADS=3, HEAD_DIM=64 unrolled.  Score and output phases: 192 MACs/cycle.
//   INT8 accumulation: ap_int<32> per score (Q.K^T); attn_out_t for output.
//
// =============================================================================

// ---------------------------------------------------------------------------
// Shape constants (ViT-Tiny specific)
// ---------------------------------------------------------------------------
#define ATTN_N_HEADS   3
#define ATTN_HEAD_DIM  64
#define ATTN_M_MAX     256
#define ATTN_TYP_M     197

// ---------------------------------------------------------------------------
// AXI packing: 128-bit, 16 INT8 per beat
// ---------------------------------------------------------------------------
typedef ap_uint<128> attn_wide_t;
static const int ATTN_PACK_FACTOR = 16;
#define ATTN_DIM_WORDS  (ATTN_HEAD_DIM / ATTN_PACK_FACTOR)   // 64/16 = 4 words/row/head

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------
//   attn_data_t  Q/K/V/O elements: INT8 (ap_int<8>), matches gemm_accel I/O.
//   attn_score_t Scaled dot-product scores. After dequant (scale_qk applied),
//                |S| <= HEAD_DIM * 127 * 127 * scale_qk. Typical: |S| < 10.
//                INT=16 with 16 frac bits covers +-32768 raw scores pre-scale.
//   attn_prob_t  Softmax probabilities in [0,1].  INT=2 gives margin.
//   attn_sum_t   Sum of exp values; M=197 < 1024 -> INT=10.
//   attn_out_t   Output accumulator: sum_j P_j * V_j.  P in [0,1], V in [-128,127],
//                sum normalised (sum P = 1) -> |O| <= 127. INT=8 sufficient.
//                32 total bits for precision.
// ---------------------------------------------------------------------------
typedef ap_int<8>        attn_data_t;    // INT8 Q/K/V/O elements
typedef ap_fixed<32, 16> attn_score_t;   // scaled attention score
typedef ap_fixed<16, 2>  attn_prob_t;    // softmax probability in [0,1]
typedef ap_fixed<24, 10> attn_sum_t;     // sum of exponentials
typedef ap_fixed<32,  8> attn_out_t;     // output accumulator (weighted sum of V)

// ---------------------------------------------------------------------------
// Top-Level Kernel
// ---------------------------------------------------------------------------
extern "C" {
void attention_accel(
    const attn_wide_t *Q,    // [N_HEADS][M][HEAD_DIM] INT8, head-major, packed
    const attn_wide_t *K,    // same layout
    const attn_wide_t *V,    // same layout
    attn_wide_t       *O,    // same layout
    int   M,                 // runtime seq_len; must be <= ATTN_M_MAX
    float scale_qk,          // = scale_q * scale_k / sqrt(HEAD_DIM) (dequant scores)
    float scale_v,           // dequant scale for V
    float scale_out          // requant scale for O
);
}

#endif // ATTENTION_KERNEL_H
