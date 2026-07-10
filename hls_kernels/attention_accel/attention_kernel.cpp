// =============================================================================
// attention_kernel.cpp -- INT8 Fused MHA HLS Kernel for ViT-Tiny on KV260
// =============================================================================
//
// Target:  KV260 (XCK26, UltraScale+)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// INT8 CHANGES vs FP16 version
// ---------------------------------
//   1. attn_data_t: ap_fixed<16,6> -> ap_int<8>.
//      ATTN_PACK_FACTOR: 8 -> 16 (16 INT8 per 128-bit word).
//      ATTN_DIM_WORDS: HEAD_DIM/PACK_FACTOR = 64/16 = 4 (vs 8 for FP16).
//      Bit slices in load/store: 16-bit -> 8-bit.
//
//   2. compute_scores: INT8*INT8 -> ap_int<32> accumulator per head-j pair.
//      S[h][j] = (attn_score_t)(int32_acc) * scale_qk  (dequantizes to float-range scores).
//
//   3. compute_output: attn_prob_t * ap_int<8> accumulated in attn_out_t.
//      Since sum(P)=1 and |V|<=127, |O|<=127 -> attn_out_t=ap_fixed<32,8> OK.
//
//   4. store_O_row: requantizes O from attn_out_t to ap_int<8> using scale_v/scale_out.
//      Packs 16 int8 per 128-bit word.
//
//   5. Softmax (row_softmax), exp LUT, AXI interfaces: unchanged.
//      LUT exp indices now receive float-range scores after scale_qk dequant.
//
// PIPELINE PHASES (per row i):
//   a. load_Q_row:       4 beats x 3 heads = 12 beats
//   b. compute_scores:   M cycles (192 MACs/cycle, N_HEADS*HEAD_DIM unrolled)
//   c. row_softmax:      3*M cycles (max, exp+sum, normalize)
//   d. compute_output:   M cycles (192 MACs/cycle)
//   e. store_O_row:      12 beats
//
// =============================================================================

#include "attention_kernel.h"

// ---------------------------------------------------------------------------
// Decomposed exp LUT (unchanged -- operates on float scores after dequant)
// ---------------------------------------------------------------------------
static const float LUT_EXP_INT[8] = {
    1.000000000f, 0.367879441f, 0.135335283f, 0.049787068f,
    0.018315639f, 0.006737947f, 0.002478752f, 0.000911882f
};

static const float LUT_EXP_FRAC[32] = {
    1.000000000f, 0.969233234f, 0.939413063f, 0.910512204f,
    0.882496903f, 0.855345531f, 0.829029083f, 0.803519368f,
    0.778800783f, 0.754839602f, 0.731615544f, 0.709105968f,
    0.687289278f, 0.666144908f, 0.645648911f, 0.625782214f,
    0.606530660f, 0.587873875f, 0.569782825f, 0.552245195f,
    0.535261429f, 0.518710806f, 0.502832570f, 0.487504551f,
    0.472366553f, 0.457833362f, 0.443747531f, 0.430081196f,
    0.417096834f, 0.404366018f, 0.391822251f, 0.379752950f
};

static attn_prob_t exp_lut_lookup(attn_score_t x) {
#pragma HLS INLINE
    attn_score_t neg_x32 = -x * (attn_score_t)32;
    int idx = (int)neg_x32;
    if (idx < 0)   idx = 0;
    if (idx > 255) idx = 255;

    int idx_int  = (idx >> 5) & 0x7;
    int idx_frac = idx & 0x1F;
    float val = LUT_EXP_INT[idx_int] * LUT_EXP_FRAC[idx_frac];
    return (attn_prob_t)val;
}

// ---------------------------------------------------------------------------
// load_K
// ---------------------------------------------------------------------------
// INT8: 8-bit slices, ATTN_PACK_FACTOR=16 per word, ATTN_DIM_WORDS=4 per row.
// ---------------------------------------------------------------------------
static void load_K(
    const attn_wide_t *K,
    attn_data_t        K_buf[ATTN_N_HEADS][ATTN_M_MAX][ATTN_HEAD_DIM],
    int M
) {
    LOAD_K_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
        LOAD_K_R: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
            const int row_base = (h * M + j) * ATTN_DIM_WORDS;
            LOAD_K_W: for (int w = 0; w < ATTN_DIM_WORDS; w++) {
#pragma HLS PIPELINE II=1
                attn_wide_t word = K[row_base + w];
                LOAD_K_E: for (int e = 0; e < ATTN_PACK_FACTOR; e++) {
#pragma HLS UNROLL
                    attn_data_t v;
                    v.range(7, 0) = word.range(8 * (e + 1) - 1, 8 * e);
                    K_buf[h][j][w * ATTN_PACK_FACTOR + e] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_V
// ---------------------------------------------------------------------------
static void load_V(
    const attn_wide_t *V,
    attn_data_t        V_buf[ATTN_N_HEADS][ATTN_M_MAX][ATTN_HEAD_DIM],
    int M
) {
    LOAD_V_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
        LOAD_V_R: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
            const int row_base = (h * M + j) * ATTN_DIM_WORDS;
            LOAD_V_W: for (int w = 0; w < ATTN_DIM_WORDS; w++) {
#pragma HLS PIPELINE II=1
                attn_wide_t word = V[row_base + w];
                LOAD_V_E: for (int e = 0; e < ATTN_PACK_FACTOR; e++) {
#pragma HLS UNROLL
                    attn_data_t v;
                    v.range(7, 0) = word.range(8 * (e + 1) - 1, 8 * e);
                    V_buf[h][j][w * ATTN_PACK_FACTOR + e] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_Q_row
// ---------------------------------------------------------------------------
// Loads one Q row across all 3 heads: 4 words x 3 heads = 12 beats.
// ---------------------------------------------------------------------------
static void load_Q_row(
    const attn_wide_t *Q,
    attn_data_t        Q_row[ATTN_N_HEADS][ATTN_HEAD_DIM],
    int row, int M
) {
#pragma HLS INLINE
    LDQ_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
        const int row_base = (h * M + row) * ATTN_DIM_WORDS;
        LDQ_W: for (int w = 0; w < ATTN_DIM_WORDS; w++) {
#pragma HLS PIPELINE II=1
            attn_wide_t word = Q[row_base + w];
            LDQ_E: for (int e = 0; e < ATTN_PACK_FACTOR; e++) {
#pragma HLS UNROLL
                attn_data_t v;
                v.range(7, 0) = word.range(8 * (e + 1) - 1, 8 * e);
                Q_row[h][w * ATTN_PACK_FACTOR + e] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// compute_scores
// ---------------------------------------------------------------------------
// INT8 Q.K^T -> INT32 accumulator per (h,j), then dequant to attn_score_t.
//
// S[h][j] = scale_qk * sum_d Q_int[h][d] * K_int[h][j][d]
//   where scale_qk = scale_q * scale_k / sqrt(HEAD_DIM).
//
// With HEAD_DIM=64 unrolled and N_HEADS=3 unrolled: 192 multiply-accumulates
// per PIPELINE cycle over j. Each ap_int<32> accumulator holds max
// HEAD_DIM * 127^2 = 64 * 16129 = 1,032,256 < 2^20 -- well within int32.
// ---------------------------------------------------------------------------
static void compute_scores(
    const attn_data_t  Q_row[ATTN_N_HEADS][ATTN_HEAD_DIM],
    const attn_data_t  K_buf[ATTN_N_HEADS][ATTN_M_MAX][ATTN_HEAD_DIM],
    attn_score_t       S    [ATTN_N_HEADS][ATTN_M_MAX],
    int M, float scale_qk
) {
#pragma HLS INLINE
    SCORE_J: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
#pragma HLS PIPELINE II=1
        SCORE_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
            ap_int<32> acc = 0;
            SCORE_D: for (int d = 0; d < ATTN_HEAD_DIM; d++) {
#pragma HLS UNROLL
                acc += (ap_int<32>)Q_row[h][d] * (ap_int<32>)K_buf[h][j][d];
            }
            // Multiply in float FIRST: (attn_score_t)acc overflows ap_fixed<32,16>
            // for |acc| > 32767 (e.g. 64*127^2 = 1,032,256 at full INT8 range).
            // The result (float)acc * scale_qk is in [-237, 237] and fits safely.
            S[h][j] = (attn_score_t)((float)acc * scale_qk);
        }
    }
}

// ---------------------------------------------------------------------------
// row_softmax (unchanged -- operates on float-range attn_score_t scores)
// ---------------------------------------------------------------------------
static void row_softmax(
    attn_score_t  S[ATTN_N_HEADS][ATTN_M_MAX],
    attn_prob_t   P[ATTN_N_HEADS][ATTN_M_MAX],
    int M
) {
#pragma HLS INLINE

    // Pass 1: per-head row max
    attn_score_t row_max[ATTN_N_HEADS];
#pragma HLS ARRAY_PARTITION variable=row_max complete
    INIT_MAX: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
        row_max[h] = (attn_score_t)(-16384.0f);  // min valid init: ap_fixed<32,16> range is [-32768,32767]
    }
    MAX_J: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
#pragma HLS PIPELINE II=1
        MAX_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
            if (S[h][j] > row_max[h]) row_max[h] = S[h][j];
        }
    }

    // Pass 2: exp(S - max), accumulate sum
    attn_sum_t sum_e[ATTN_N_HEADS];
#pragma HLS ARRAY_PARTITION variable=sum_e complete
    INIT_SUM: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
        sum_e[h] = 0;
    }
    EXP_J: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
#pragma HLS PIPELINE II=1
        EXP_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
            attn_score_t shifted = S[h][j] - row_max[h];
            attn_prob_t  e       = exp_lut_lookup(shifted);
            P[h][j]              = e;
            sum_e[h]            += (attn_sum_t)e;
        }
    }

    // Pass 3: normalize (3 float reciprocals, shared fdiv unit)
    attn_prob_t inv_sum[ATTN_N_HEADS];
#pragma HLS ARRAY_PARTITION variable=inv_sum complete
    INV: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
        float s_f = (float)sum_e[h];
        inv_sum[h] = (attn_prob_t)(1.0f / s_f);
    }
    NORM_J: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
#pragma HLS PIPELINE II=1
        NORM_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
            P[h][j] = P[h][j] * inv_sum[h];
        }
    }
}

// ---------------------------------------------------------------------------
// compute_output
// ---------------------------------------------------------------------------
// O_accum[h][d] = sum_j P[h][j] * V_int[h][j][d]  (accumulated in attn_out_t)
//
// P in [0,1], V_int in [-128,127], sum(P)=1 -> |O_accum| <= 127.
// attn_out_t = ap_fixed<32,8>: INT=8 gives range [-128,128), sufficient.
// ---------------------------------------------------------------------------
static void compute_output(
    const attn_prob_t  P    [ATTN_N_HEADS][ATTN_M_MAX],
    const attn_data_t  V_buf[ATTN_N_HEADS][ATTN_M_MAX][ATTN_HEAD_DIM],
    attn_out_t         O_row[ATTN_N_HEADS][ATTN_HEAD_DIM],
    int M
) {
#pragma HLS INLINE

    INIT_O_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
        INIT_O_D: for (int d = 0; d < ATTN_HEAD_DIM; d++) {
#pragma HLS UNROLL
            O_row[h][d] = (attn_out_t)0;
        }
    }
    OUT_J: for (int j = 0; j < M; j++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
#pragma HLS PIPELINE II=1
        OUT_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
#pragma HLS UNROLL
            attn_prob_t p = P[h][j];
            OUT_D: for (int d = 0; d < ATTN_HEAD_DIM; d++) {
#pragma HLS UNROLL
                attn_out_t v_val = (attn_out_t)V_buf[h][j][d];
                attn_out_t prod = p * v_val;
                O_row[h][d] += prod;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// store_O_row
// ---------------------------------------------------------------------------
// Requantizes O_accum -> INT8 using combined scale (scale_v / scale_out),
// then packs 16 INT8 per 128-bit word.
//
// O_float = O_accum * scale_v    (dequant V-space accumulator)
// O_int8  = clamp(round(O_float / scale_out), -128, 127)
//          = clamp(round(O_accum * (scale_v / scale_out)), -128, 127)
// ---------------------------------------------------------------------------
static void store_O_row(
    attn_wide_t       *O,
    const attn_out_t   O_row[ATTN_N_HEADS][ATTN_HEAD_DIM],
    float              combined_scale,   // = scale_v / scale_out
    int row, int M
) {
#pragma HLS INLINE
    STO_H: for (int h = 0; h < ATTN_N_HEADS; h++) {
        const int row_base = (h * M + row) * ATTN_DIM_WORDS;
        STO_W: for (int w = 0; w < ATTN_DIM_WORDS; w++) {
#pragma HLS PIPELINE II=1
            attn_wide_t word = (attn_wide_t)0;
            STO_E: for (int e = 0; e < ATTN_PACK_FACTOR; e++) {
#pragma HLS UNROLL
                int d = w * ATTN_PACK_FACTOR + e;
                float y_f = (float)O_row[h][d] * combined_scale;
                int q = (int)(y_f >= 0.0f ? y_f + 0.5f : y_f - 0.5f);
                int q_clamped = (q > 127) ? 127 : (q < -128) ? -128 : q;
                attn_data_t y = (attn_data_t)q_clamped;
                word.range(8 * (e + 1) - 1, 8 * e) = y.range(7, 0);
            }
            O[row_base + w] = word;
        }
    }
}

// =============================================================================
// Top-Level Kernel
// =============================================================================
extern "C" {
void attention_accel(
    const attn_wide_t *Q,
    const attn_wide_t *K,
    const attn_wide_t *V,
    attn_wide_t       *O,
    int   M,
    float scale_qk,
    float scale_v,
    float scale_out
) {
    // -------------------------------------------------------------------------
    // AXI Interfaces
    // -------------------------------------------------------------------------
    // Four independent bundles (Q/K/V on read, O on write).
    // depth = N_HEADS * M_MAX * HEAD_DIM / ATTN_PACK_FACTOR
    //       = 3 * 256 * 64 / 16 = 3072 words (vs 6144 for FP16).
    //
#pragma HLS INTERFACE m_axi port=Q offset=slave bundle=gmem0 depth=3072 \
                      max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=K offset=slave bundle=gmem1 depth=3072 \
                      max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=V offset=slave bundle=gmem2 depth=3072 \
                      max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=O offset=slave bundle=gmem3 depth=3072 \
                      max_write_burst_length=64

#pragma HLS INTERFACE s_axilite port=M
#pragma HLS INTERFACE s_axilite port=scale_qk
#pragma HLS INTERFACE s_axilite port=scale_v
#pragma HLS INTERFACE s_axilite port=scale_out
#pragma HLS INTERFACE s_axilite port=return

    // Share float reciprocal across the 3 inv_sum operations in row_softmax.
#pragma HLS ALLOCATION operation instances=fdiv limit=1

    // -------------------------------------------------------------------------
    // On-chip storage
    // -------------------------------------------------------------------------
    // K_buf / V_buf: 3 x 256 x 64 x 1 byte = 48 KB each (INT8, half of FP16).
    //   complete dim=1 (3 head banks) + complete dim=3 (64 d-lane banks) =
    //   192 LUTRAM banks per buffer, 256 entries x 1 byte each.
    //
    static attn_data_t K_buf[ATTN_N_HEADS][ATTN_M_MAX][ATTN_HEAD_DIM];
    static attn_data_t V_buf[ATTN_N_HEADS][ATTN_M_MAX][ATTN_HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=K_buf complete dim=1
#pragma HLS ARRAY_PARTITION variable=K_buf complete dim=3
#pragma HLS ARRAY_PARTITION variable=V_buf complete dim=1
#pragma HLS ARRAY_PARTITION variable=V_buf complete dim=3
#pragma HLS BIND_STORAGE variable=K_buf type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=V_buf type=ram_2p impl=lutram

    // Per-row scratch
    attn_data_t  Q_row[ATTN_N_HEADS][ATTN_HEAD_DIM];
    attn_score_t S    [ATTN_N_HEADS][ATTN_M_MAX];
    attn_prob_t  P    [ATTN_N_HEADS][ATTN_M_MAX];
    attn_out_t   O_row[ATTN_N_HEADS][ATTN_HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=Q_row complete dim=1
#pragma HLS ARRAY_PARTITION variable=Q_row complete dim=2
#pragma HLS ARRAY_PARTITION variable=S     complete dim=1
#pragma HLS ARRAY_PARTITION variable=P     complete dim=1
#pragma HLS ARRAY_PARTITION variable=O_row complete dim=1
#pragma HLS ARRAY_PARTITION variable=O_row complete dim=2

    // -------------------------------------------------------------------------
    // Phase A -- load K and V (independent bundles gmem1/gmem2)
    // -------------------------------------------------------------------------
    load_K(K, K_buf, M);
    load_V(V, V_buf, M);

    // Precompute scale for output requantization (once per call)
    float combined_scale = scale_v / scale_out;

    // -------------------------------------------------------------------------
    // Phase B -- per-row attention pipeline
    // -------------------------------------------------------------------------
    ROW: for (int i = 0; i < M; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=ATTN_M_MAX avg=ATTN_TYP_M
        load_Q_row    (Q, Q_row, i, M);
        compute_scores(Q_row, K_buf, S, M, scale_qk);
        row_softmax   (S, P, M);
        compute_output(P, V_buf, O_row, M);
        store_O_row   (O, O_row, combined_scale, i, M);
    }
}
} // extern "C"
