// =============================================================================
// layernorm_kernel.cpp -- INT8 LayerNorm HLS Kernel for ViT-Tiny on KV260
// =============================================================================
//
// Target:  KV260 (XCK26, UltraScale+)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// INT8 CHANGES vs FP16 Session 2
// ---------------------------------
//   1. ln_data_t: ap_fixed<16,6> -> ap_int<8>.
//      LN_PACK_FACTOR: 8 -> 16 (16 int8 per 128-bit AXI beat).
//      Bit slices: 16-bit -> 8-bit in load and store loops.
//
//   2. ln_accum_t: ap_fixed<32,20> -> ap_int<32>.
//      Mean accumulation: INT32 can hold 192 * 127 = 24384. ✓
//      Sum-of-squares:    INT32 holds up to 192 * 255^2 ≈ 12.5M < 2^24. ✓
//
//   3. load_row_and_sum: accumulates int8 values into int32 lane sums.
//      LN_PE_D=16 lanes; D=192 gives 12 pipeline cycles per row.
//
//   4. compute_variance_sum: computes (X_int - mean_int)^2 differences.
//      Scale cancels -- mean_int and X_int are both in INT8 space.
//      diff range: [-255, 255] -> diff^2: [0, 65025]. INT32 accumulator OK.
//
//   5. store_row_affine: converts from int space to float, applies gamma/beta,
//      requantizes to INT8, packs 16 per 128-bit word.
//      invstd is float (one hls::rsqrtf per row).
//
// =============================================================================

#include "layernorm_kernel.h"

// ---------------------------------------------------------------------------
// load_affine (unchanged -- gamma/beta stay narrow FP16)
// ---------------------------------------------------------------------------
static void load_affine(
    const ln_affine_t *gamma,
    const ln_affine_t *beta,
    ln_affine_t local_gamma[LN_D_MAX],
    ln_affine_t local_beta [LN_D_MAX],
    int D
) {
#pragma HLS INLINE
    LOAD_AFFINE: for (int d = 0; d < LN_D_MAX; d++) {
#pragma HLS PIPELINE II=1
        if (d < D) {
            local_gamma[d] = gamma[d];
            local_beta [d] = beta [d];
        } else {
            local_gamma[d] = (ln_affine_t)0;
            local_beta [d] = (ln_affine_t)0;
        }
    }
}

// ---------------------------------------------------------------------------
// load_row_and_sum
// ---------------------------------------------------------------------------
// Reads LN_PACK_FACTOR=16 INT8 elements per 128-bit AXI beat.
// D=192 -> 12 words per row.  Per-row load+sum: 12 cycles.
//
// 8-bit slice per element; sign-preserving cast to ap_int<8>.
// Accumulates into LN_PE_D=16 lane INT32 sums with cyclic assignment,
// then reduces with unrolled tree sum.
// ---------------------------------------------------------------------------
static void load_row_and_sum(
    const ln_wide_t *X,
    ln_data_t        row_buf[LN_D_MAX],
    ln_accum_t      &sum_x,
    int row,
    int D
) {
#pragma HLS INLINE

    ln_accum_t lane_sum[LN_PE_D];
#pragma HLS ARRAY_PARTITION variable=lane_sum complete
    INIT_LANE_SUM: for (int p = 0; p < LN_PE_D; p++) {
#pragma HLS UNROLL
        lane_sum[p] = (ln_accum_t)0;
    }

    const int D_words        = D / LN_PACK_FACTOR;   // e.g. 192/16 = 12
    const int row_base_words = row * D_words;

    LOAD_SUM_WORD: for (int w = 0; w < D_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=2 max=LN_D_MAX/LN_PACK_FACTOR avg=12
#pragma HLS PIPELINE II=1
        ln_wide_t word = X[row_base_words + w];
        UNPACK_LN: for (int e = 0; e < LN_PACK_FACTOR; e++) {
#pragma HLS UNROLL
            int d = w * LN_PACK_FACTOR + e;
            ln_data_t v;
            v.range(7, 0) = word.range(8 * (e + 1) - 1, 8 * e);
            row_buf[d] = v;
            int lane = d & (LN_PE_D - 1);
            lane_sum[lane] += (ln_accum_t)v;
        }
    }

    ln_accum_t s = (ln_accum_t)0;
    TREE: for (int p = 0; p < LN_PE_D; p++) {
#pragma HLS UNROLL
        s += lane_sum[p];
    }
    sum_x = s;
}

// ---------------------------------------------------------------------------
// compute_variance_sum
// ---------------------------------------------------------------------------
// Computes sum((X_int - mean_int)^2) in INT32.
// Scale cancels: (X_float - mean_float)^2 / std_float^2
//               = (X_int  - mean_int )^2 / std_int ^2
// So variance is computed in integer space with no loss of normalization.
//
// diff range: X_int in [-128,127], mean_int in [-128,127] ->
//   diff in [-255,255] -> diff^2 in [0,65025].
// Sum of 192 such values: max 192*65025 ≈ 12.5M < 2^24, fits in INT32.
// ---------------------------------------------------------------------------
static void compute_variance_sum(
    const ln_data_t  row_buf[LN_D_MAX],
    ln_stat_t        mean,
    ln_accum_t      &sum_sq,
    int D
) {
#pragma HLS INLINE

    ln_accum_t lane_sumsq[LN_PE_D];
#pragma HLS ARRAY_PARTITION variable=lane_sumsq complete
    INIT_LANE_SQ: for (int p = 0; p < LN_PE_D; p++) {
#pragma HLS UNROLL
        lane_sumsq[p] = (ln_accum_t)0;
    }

    const int full_strides = D / LN_PE_D;
    const int tail         = D - full_strides * LN_PE_D;

    VAR_SUM: for (int s_idx = 0; s_idx < full_strides; s_idx++) {
#pragma HLS LOOP_TRIPCOUNT min=2 max=LN_D_MAX/LN_PE_D avg=12
#pragma HLS PIPELINE II=1
        VAR_LANE: for (int p = 0; p < LN_PE_D; p++) {
#pragma HLS UNROLL
            int idx = s_idx * LN_PE_D + p;
            // mean is ln_stat_t (fixed-point); cast row_buf to same type for diff
            ln_stat_t diff = (ln_stat_t)row_buf[idx] - mean;
            lane_sumsq[p] += (ln_accum_t)(diff * diff);
        }
    }

    VAR_TAIL: for (int p = 0; p < tail; p++) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=LN_PE_D-1 avg=0
#pragma HLS PIPELINE II=1
        int idx = full_strides * LN_PE_D + p;
        ln_stat_t diff = (ln_stat_t)row_buf[idx] - mean;
        lane_sumsq[p] += (ln_accum_t)(diff * diff);
    }

    ln_accum_t acc = (ln_accum_t)0;
    VAR_TREE: for (int p = 0; p < LN_PE_D; p++) {
#pragma HLS UNROLL
        acc += lane_sumsq[p];
    }
    sum_sq = acc;
}

// ---------------------------------------------------------------------------
// store_row_affine
// ---------------------------------------------------------------------------
// Applies affine transform, requantizes to INT8, packs 16 per 128-bit word.
//
// Per element:
//   diff    = (float)(X_int[d] - mean_int)
//   norm    = diff * invstd              (float)
//   Y_float = norm * gamma[d] + beta[d] (float)
//   Y_int8  = clamp(round(Y_float / scale_out), -128, 127)
//
// LN_PACK_FACTOR=16 lanes unrolled inside PIPELINE II=1 word loop.
// row_buf, local_gamma, local_beta are cyclic-partitioned (factor=16),
// so 16 simultaneous reads at d=w*16..w*16+15 hit distinct banks.
// ---------------------------------------------------------------------------
static void store_row_affine(
    ln_wide_t         *Y,
    const ln_data_t    row_buf   [LN_D_MAX],
    const ln_affine_t  local_gamma[LN_D_MAX],
    const ln_affine_t  local_beta [LN_D_MAX],
    ln_stat_t          mean,
    ln_invstd_t        invstd,
    float              scale_out,
    int row,
    int D
) {
#pragma HLS INLINE

    const float rq_scale_r   = 1.0f / scale_out;
    const int   D_words       = D / LN_PACK_FACTOR;
    const int   row_base_words = row * D_words;

    STORE_ROW_WORD: for (int w = 0; w < D_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=2 max=LN_D_MAX/LN_PACK_FACTOR avg=12
#pragma HLS PIPELINE II=1
        ln_wide_t word = (ln_wide_t)0;
        PACK_LN: for (int e = 0; e < LN_PACK_FACTOR; e++) {
#pragma HLS UNROLL
            int d = w * LN_PACK_FACTOR + e;

            // Compute normalized value in float
            float diff   = (float)((ln_stat_t)row_buf[d] - mean);
            float norm   = diff * invstd;
            float y_f    = norm * (float)local_gamma[d] + (float)local_beta[d];

            // Requantize to INT8
            float q_f    = y_f * rq_scale_r;
            ap_int<32> q = (ap_int<32>)(q_f >= 0.0f ? q_f + 0.5f : q_f - 0.5f);
            ln_data_t  y = (q > (ap_int<32>)127)   ? (ln_data_t) 127
                         : (q < (ap_int<32>)(-128)) ? (ln_data_t)(-128)
                         : (ln_data_t)q;

            // Pack 8-bit result
            word.range(8 * (e + 1) - 1, 8 * e) = y.range(7, 0);
        }
        Y[row_base_words + w] = word;
    }
}

// =============================================================================
// Top-Level Kernel
// =============================================================================
extern "C" {
void layernorm_accel(
    const ln_wide_t   *X,
    const ln_affine_t *gamma,
    const ln_affine_t *beta,
    ln_wide_t         *Y,
    int   M,
    int   D,
    float eps,
    float scale_out
) {
    // -------------------------------------------------------------------------
    // AXI Interface
    // -------------------------------------------------------------------------
    // X, Y: 128-bit INT8 ports (16 elements/beat).
    //   depth = D_MAX * M_MAX / LN_PACK_FACTOR = 256*256/16 = 4096 words.
    //   For ViT-Tiny D=192, M=197: 192*197/16 = 2364 words used.
    //
    // gamma, beta: narrow FP16 (ap_fixed<16,6>*), depth=LN_D_MAX=256.
    //
    // scale_out: s_axilite register (float, single requant scale per call).
    //
#pragma HLS INTERFACE m_axi port=X     offset=slave bundle=gmem0 depth=4096 \
                      max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=gamma offset=slave bundle=gmem1 depth=256  \
                      max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=beta  offset=slave bundle=gmem2 depth=256  \
                      max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=Y     offset=slave bundle=gmem3 depth=4096 \
                      max_write_burst_length=64

#pragma HLS INTERFACE s_axilite port=M
#pragma HLS INTERFACE s_axilite port=D
#pragma HLS INTERFACE s_axilite port=eps
#pragma HLS INTERFACE s_axilite port=scale_out
#pragma HLS INTERFACE s_axilite port=return

    // One float rsqrt per row; share the unit across the 3 usages in row_softmax.
#pragma HLS ALLOCATION operation instances=frsqrt limit=1

    // -------------------------------------------------------------------------
    // On-chip storage
    // -------------------------------------------------------------------------
    // row_buf, local_gamma, local_beta: cyclic factor=16 for 16-lane parallel
    // access in compute_variance_sum and store_row_affine.
    //
    ln_data_t    row_buf     [LN_D_MAX];
    ln_affine_t  local_gamma [LN_D_MAX];
    ln_affine_t  local_beta  [LN_D_MAX];

#pragma HLS ARRAY_PARTITION variable=row_buf     cyclic factor=16 dim=1
#pragma HLS ARRAY_PARTITION variable=local_gamma cyclic factor=16 dim=1
#pragma HLS ARRAY_PARTITION variable=local_beta  cyclic factor=16 dim=1

    // -------------------------------------------------------------------------
    // Pre-load affine parameters (once per kernel call, ~LN_D_MAX/1 = 256 cycles)
    // -------------------------------------------------------------------------
    load_affine(gamma, beta, local_gamma, local_beta, D);

    // Precompute 1/D in float for mean and variance division.
    // Using ap_fixed for the division overflows: sum_sq can be up to
    // D * 255^2 ≈ 12.5M which exceeds ap_fixed<32,20>'s max of ~524K.
    float inv_D_f = 1.0f / (float)D;

    // -------------------------------------------------------------------------
    // Main row loop
    // -------------------------------------------------------------------------
    ROW_LOOP: for (int i = 0; i < M; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=LN_MAX_M avg=LN_TYP_M

        // Pass 1: load row + compute sum in INT32
        ln_accum_t sum_x;
        load_row_and_sum(X, row_buf, sum_x, i, D);

        // Mean: divide in float (no overflow), then convert to fixed-point for
        // use in compute_variance_sum and store_row_affine.
        float mean_f = (float)(int)sum_x * inv_D_f;
        ln_stat_t mean = (ln_stat_t)mean_f;

        // Pass 2: sum of squared differences (in INT32)
        ln_accum_t sum_sq;
        compute_variance_sum(row_buf, mean, sum_sq, D);

        // Variance: sum_sq up to D*255^2 ≈ 12.5M — divide in float to avoid overflow.
        float var_f   = (float)(int)sum_sq * inv_D_f + eps;
        float inv_f   = hls::rsqrtf(var_f);
        ln_invstd_t invstd = (ln_invstd_t)inv_f;

        // Pass 3: normalize + affine + requant + pack + store
        store_row_affine(Y, row_buf, local_gamma, local_beta,
                         mean, invstd, scale_out, i, D);
    }
}
} // extern "C"
