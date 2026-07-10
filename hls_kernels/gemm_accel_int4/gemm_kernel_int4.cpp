// =============================================================================
// gemm_kernel_int4.cpp -- Tiled INT4 GEMM HLS Kernel for ViT-Tiny on KV260
// =============================================================================
//
// Target:  KV260 (XCK26, UltraScale+)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// Design summary:
//   - INT4 activations and weights (A, B) packed 32 per 128-bit AXI beat.
//   - INT8 outputs (C) packed 16 per 128-bit AXI beat (unchanged from INT8 kernel).
//   - TILE_N doubled (64->128) to exploit 2x bandwidth per AXI beat.
//   - DSP packing: 3 INT4 B-values per DSP (8-bit guard, max|b_i*a|=64<128).
//   - M-unroll x2: 2 output rows computed per pipeline cycle.
//   - Combined: ~258 MACs/cycle at 250 MHz = ~64 GOPS peak (vs 32 GOPS INT8).
//   - Weight BRAM cache: 4608 words (half the 9216-word INT8 cache).
//
// =============================================================================

#include "gemm_kernel_int4.h"

// ---------------------------------------------------------------------------
// gelu_plin_f  (identical to INT8 version -- float, LUT-based, 8 segments)
// ---------------------------------------------------------------------------
static float gelu_plin_f(float x) {
#pragma HLS INLINE
    if (x <= -4.0f) return 0.0f;
    if (x >=  4.0f) return x;
    float r;
    if      (x < -3.0f) r =  0.0f       + (-0.04554f) * (x + 4.0f);
    else if (x < -2.0f) r =  0.0f       + (-0.04554f) * (x + 3.0f);
    else if (x < -1.0f) r = -0.04554f   + (-0.11312f) * (x + 2.0f);
    else if (x <  0.0f) r = -0.15866f   + ( 0.15866f) * (x + 1.0f);
    else if (x <  1.0f) r =  0.0f       + ( 0.84134f) *  x;
    else if (x <  2.0f) r =  0.84134f   + ( 1.11312f) * (x - 1.0f);
    else if (x <  3.0f) r =  1.95446f   + ( 1.03940f) * (x - 2.0f);
    else                r =  2.99386f   + ( 1.00614f) * (x - 3.0f);
    return r;
}

// ---------------------------------------------------------------------------
// load_A_tile
// ---------------------------------------------------------------------------
// Loads a TILE_M x TILE_K block of INT4 activations from the 128-bit AXI port.
// PACK_FACTOR=32: one 128-bit word holds 32 INT4 elements.
// LOAD_WORDS_A = TILE_K/32 = 1 word per A row.
//
// NOT INLINED -- required for DATAFLOW task identification.
// ---------------------------------------------------------------------------
static void load_A_tile(
    const wide_t *A,
    data_t        local_A[TILE_M][TILE_K],
    int m_off, int k_off,
    int M,     int K,
    int tile_m, int tile_k
) {
    INIT_A_ROW: for (int i = 0; i < TILE_M; i++) {
#pragma HLS PIPELINE II=1
        INIT_A_COL: for (int j = 0; j < TILE_K; j++) {
#pragma HLS UNROLL
            local_A[i][j] = (data_t)0;
        }
    }

    const int k_stride_words = K / PACK_FACTOR;
    const int n_words        = tile_k / PACK_FACTOR;   // TILE_K/32 = 1

    LOAD_A_ROW: for (int i = 0; i < tile_m; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_M avg=TILE_M
        const int row_base = (m_off + i) * k_stride_words + k_off / PACK_FACTOR;
        LOAD_A_WORD: for (int w = 0; w < n_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_K/PACK_FACTOR avg=TILE_K/PACK_FACTOR
#pragma HLS PIPELINE II=1
            wide_t word = A[row_base + w];
            UNPACK_A: for (int e = 0; e < PACK_FACTOR; e++) {
#pragma HLS UNROLL
                // 4-bit slice: sign-preserving reinterpretation of ap_uint<4> to ap_int<4>
                local_A[i][w * PACK_FACTOR + e].range(3, 0) =
                    word.range(4 * (e + 1) - 1, 4 * e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_B_tile
// ---------------------------------------------------------------------------
// Loads a TILE_K x TILE_N block of INT4 weights from the weight BRAM cache.
// LOAD_WORDS_B = TILE_N/32 = 4 words per B row.
//
// NOT INLINED -- required for DATAFLOW task identification.
// ---------------------------------------------------------------------------
static void load_B_tile(
    const wide_t *B,
    weight_t      local_B[TILE_K][TILE_N],
    int k_off, int n_off,
    int K,     int N,
    int tile_k, int tile_n
) {
    INIT_B_ROW: for (int i = 0; i < TILE_K; i++) {
#pragma HLS PIPELINE II=1
        INIT_B_COL: for (int j = 0; j < TILE_N; j++) {
#pragma HLS UNROLL
            local_B[i][j] = (weight_t)0;
        }
    }

    const int n_stride_words = N / PACK_FACTOR;
    const int n_words        = tile_n / PACK_FACTOR;   // TILE_N/32 = 4

    LOAD_B_ROW: for (int i = 0; i < tile_k; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_K avg=TILE_K
        const int row_base = (k_off + i) * n_stride_words + n_off / PACK_FACTOR;
        LOAD_B_WORD: for (int w = 0; w < n_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_N/PACK_FACTOR avg=TILE_N/PACK_FACTOR
#pragma HLS PIPELINE II=1
            wide_t word = B[row_base + w];
            UNPACK_B: for (int e = 0; e < PACK_FACTOR; e++) {
#pragma HLS UNROLL
                local_B[i][w * PACK_FACTOR + e].range(3, 0) =
                    word.range(4 * (e + 1) - 1, 4 * e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_bias_tile
// ---------------------------------------------------------------------------
static void load_bias_tile(
    const bias_t *bias,
    bias_t        local_bias[TILE_N],
    int n_off, int N, int tile_n
) {
#pragma HLS INLINE
    LOAD_BIAS: for (int j = 0; j < TILE_N; j++) {
#pragma HLS PIPELINE II=1
        int col = n_off + j;
        if (j < tile_n && col < N)
            local_bias[j] = bias[col];
        else
            local_bias[j] = (bias_t)0;
    }
}

// ---------------------------------------------------------------------------
// compute_tile
// ---------------------------------------------------------------------------
// DSP-packed INT4 x INT4 -> INT16 accumulation, 2 M-rows per cycle.
//
// Direct INT4 x INT4 multiply-accumulate -- no DSP packing.
//
// The 2-element DSP packing scheme (b_packed + subtract-before-shift extract)
// was intended to reuse one DSP48E2 for two MACs, but in practice the
// extraction overhead (subtract, shift, range slice) adds retiming logic that
// costs MORE LUTs than the multipliers save.  Direct 4x4-bit multiplies use
// ~6-8 LUTs each and produce 8-bit products -- far cheaper than the packing
// scaffold.
//
// Loop structure (unchanged):
//   COMPUTE_K: over TILE_K=32   (outer)
//   COMPUTE_M: over TILE_M=32, step=2  (M-unroll x2, pipelined II=1)
//   COMPUTE_N: over TILE_N=128, step=2 (fully unrolled, 64 j-pairs)
//   Total trip count per K-tile: 32 * 16 = 512 cycles
//   MACs per cycle: 2 rows * 64 j-pairs * 2 MACs/pair = 256 MACs/cycle
//   Peak: 256 MACs * 250 MHz = 64 GOPS (same as DSP-packed variant)
//
// Accumulator INT16 headroom:
//   max|INT4 * INT4| = 8 * 8 = 64 per MAC.
//   max accumulated = TILE_K * 64 = 32 * 64 = 2048 < 32767 -- INT16 safe.
//
// LUT estimate (direct MAC vs DSP-packed):
//   Direct 4x4-bit mul: ~8 LUTs each * 256 = 2048 LUTs
//   DSP-packed (was):   extraction overhead dominated, ~22000 LUTs total
//   Expected saving:    ~20000 LUTs, total kernel ~80% LUT utilization.
//
// ARRAY_PARTITION requirements (unchanged):
//   local_A: cyclic factor=2 dim=1  -> even/odd M-rows in separate banks
//   local_B: complete dim=2         -> all N columns independently accessible
//   local_C: cyclic factor=2 dim=1 + complete dim=2 -> no bank conflict at II=1
//
// NOT INLINED -- required for DATAFLOW task identification.
// ---------------------------------------------------------------------------
static void compute_tile(
    data_t   local_A[TILE_M][TILE_K],
    weight_t local_B[TILE_K][TILE_N],
    accum_t  local_C[TILE_M][TILE_N]
) {
    COMPUTE_K: for (int k = 0; k < TILE_K; k++) {
        COMPUTE_M: for (int i = 0; i < TILE_M; i += 2) {
#pragma HLS PIPELINE II=1
            // Load two A rows once per pipeline iteration (shared across j).
            data_t a0 = local_A[i    ][k];
            data_t a1 = local_A[i + 1][k];

            COMPUTE_N: for (int j = 0; j < TILE_N; j += 2) {
#pragma HLS UNROLL
                // Direct INT4 x INT4 multiplies -- no DSP packing.
                // Products are 8-bit (INT4*INT4 = [-64, 64] fits INT8).
                // Cast to accum_t (INT16) before accumulation to avoid overflow.
                data_t   b0 = local_B[k][j    ];
                data_t   b1 = local_B[k][j + 1];

                local_C[i    ][j    ] += (accum_t)(a0 * b0);
                local_C[i    ][j + 1] += (accum_t)(a0 * b1);
                local_C[i + 1][j    ] += (accum_t)(a1 * b0);
                local_C[i + 1][j + 1] += (accum_t)(a1 * b1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// activate_store_tile_C
// ---------------------------------------------------------------------------
// Fused dequant -> bias -> activation -> requant -> pack -> store.
// Output is INT8 packed 16 per 128-bit word (PACK_FACTOR_C=16).
//
// STORE_WIDTH=8 lanes per cycle, PACK_FACTOR_C/STORE_WIDTH=2 chunks per word.
// Identical logic to INT8 version; only the dq_scale inputs differ.
//
// NOTE: The output stride uses PACK_FACTOR_C=16 (INT8 packing), not the
// INT4 PACK_FACTOR=32 used for A and B.
// ---------------------------------------------------------------------------
static void activate_store_tile_C(
    wide_t  *C,
    accum_t  local_C[TILE_M][TILE_N],
    bias_t   local_bias[TILE_N],
    int m_off, int n_off,
    int M,     int N,
    int tile_m, int tile_n,
    float scale_in, float scale_w, float scale_out,
    int use_bias, int use_relu, int use_gelu
) {
#pragma HLS INLINE

    const float dq_scale   = scale_in * scale_w;
    const float rq_scale_r = 1.0f / scale_out;

    // C output uses INT8 packing (16 per 128-bit word)
    const int n_stride_words = N / PACK_FACTOR_C;
    const int n_words        = tile_n / PACK_FACTOR_C;

    ap_uint<8> packed[PACK_FACTOR_C];
#pragma HLS ARRAY_PARTITION variable=packed complete

    FUSED_M: for (int i = 0; i < tile_m; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_M avg=TILE_M
        const int row_base = (m_off + i) * n_stride_words + n_off / PACK_FACTOR_C;

        FUSED_WORD: for (int wj = 0; wj < n_words; wj++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_N/PACK_FACTOR_C avg=TILE_N/PACK_FACTOR_C

            FUSED_CHUNK: for (int c = 0; c < PACK_FACTOR_C / STORE_WIDTH; c++) {
#pragma HLS PIPELINE II=1
                FUSED_LANE: for (int e = 0; e < STORE_WIDTH; e++) {
#pragma HLS UNROLL
                    int j = wj * PACK_FACTOR_C + c * STORE_WIDTH + e;

                    float fval = (float)local_C[i][j] * dq_scale;

                    if (use_bias) fval += (float)local_bias[j];

                    float out_f;
                    if (use_gelu)
                        out_f = gelu_plin_f(fval);
                    else if (use_relu)
                        out_f = (fval < 0.0f) ? 0.0f : fval;
                    else
                        out_f = fval;

                    float q_f = out_f * rq_scale_r;
                    ap_int<32> q = (ap_int<32>)(q_f >= 0.0f ? q_f + 0.5f : q_f - 0.5f);
                    ap_int<8> out_val = (q > (ap_int<32>) 127)  ? (ap_int<8>) 127
                                     : (q < (ap_int<32>)(-128)) ? (ap_int<8>)(-128)
                                     : (ap_int<8>)q;

                    packed[c * STORE_WIDTH + e] = out_val.range(7, 0);
                }
            }

            // Assemble INT8 staging buffer into 128-bit word and write
            wide_t word = (wide_t)0;
            PACK_WORD: for (int e = 0; e < PACK_FACTOR_C; e++) {
#pragma HLS UNROLL
                word.range(8 * (e + 1) - 1, 8 * e) = packed[e];
            }
            C[row_base + wj] = word;
        }
    }
}

// =============================================================================
// Top-Level Kernel
// =============================================================================
extern "C" {
void gemm_accel_int4(
    const wide_t *A,
    const wide_t *B,
    const bias_t *bias,
    wide_t       *C,
    int M,
    int N,
    int K,
    float scale_in,
    float scale_w,
    float scale_out,
    int use_bias,
    int use_relu,
    int use_gelu,
    int refresh_weights
) {
    // -------------------------------------------------------------------------
    // AXI Interface Pragmas
    // -------------------------------------------------------------------------
    // A: 128-bit, 32 INT4 per beat.  depth = MAX_M * MAX_K / PACK_FACTOR = 256*768/32 = 6144
    // B: 128-bit; accessed only during cache fill.  burst_length=256.
    // C: 128-bit, 16 INT8 per beat.  depth = MAX_M * MAX_N / PACK_FACTOR_C = 256*768/16 = 12288
    // bias: narrow ap_fixed<16,6>*, depth=768 (max N for ViT-Tiny MLP).
    //
#pragma HLS INTERFACE m_axi port=A    offset=slave bundle=gmem0 depth=6144  \
                      max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=B    offset=slave bundle=gmem1 depth=4608  \
                      max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=bias offset=slave bundle=gmem2 depth=768   \
                      max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=C    offset=slave bundle=gmem3 depth=12288 \
                      max_write_burst_length=256

#pragma HLS INTERFACE s_axilite port=M
#pragma HLS INTERFACE s_axilite port=N
#pragma HLS INTERFACE s_axilite port=K
#pragma HLS INTERFACE s_axilite port=scale_in
#pragma HLS INTERFACE s_axilite port=scale_w
#pragma HLS INTERFACE s_axilite port=scale_out
#pragma HLS INTERFACE s_axilite port=use_bias
#pragma HLS INTERFACE s_axilite port=use_relu
#pragma HLS INTERFACE s_axilite port=use_gelu
#pragma HLS INTERFACE s_axilite port=refresh_weights
#pragma HLS INTERFACE s_axilite port=return

    // -------------------------------------------------------------------------
    // Weight BRAM Cache (static -- retains state across kernel calls)
    // -------------------------------------------------------------------------
    // INT4 packing: 4608 words = 4608 * 32 INT4 = 147456 elements max.
    // Covers largest ViT-Tiny weight matrix (768*192=147456) exactly.
    // Half the BRAM cost of INT8 version (9216->4608 words, 32->16 BRAMs).
    //
    static wide_t B_cache[B_CACHE_WORDS];
#pragma HLS BIND_STORAGE variable=B_cache type=ram_2p impl=bram

    if (refresh_weights) {
        int total_words = K * (N / PACK_FACTOR);
        CACHE_FILL: for (int w = 0; w < total_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=1152 max=B_CACHE_WORDS avg=3072
#pragma HLS PIPELINE II=1
            B_cache[w] = B[w];
        }
    }

    // -------------------------------------------------------------------------
    // Local Tile Buffers
    // -------------------------------------------------------------------------
    // local_A[32][32]:  1 KB;  cyclic-2 M-banks (M-unroll)
    // local_B[32][128]: 4 KB;  128 N-banks (complete dim=2)
    // local_C[32][128]: 8 KB;  128 N-banks x cyclic-2 M-banks (INT16 accum)
    // local_bias[128]:  256 B register array
    //
    data_t   local_A[TILE_M][TILE_K];
    weight_t local_B[TILE_K][TILE_N];
    accum_t  local_C[TILE_M][TILE_N];
    bias_t   local_bias[TILE_N];

#pragma HLS ARRAY_PARTITION variable=local_A cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=local_B complete dim=2
#pragma HLS ARRAY_PARTITION variable=local_C cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=local_C complete dim=2
#pragma HLS ARRAY_PARTITION variable=local_bias complete

#pragma HLS BIND_STORAGE variable=local_A type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=local_B type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=local_C type=ram_2p impl=lutram

    // -------------------------------------------------------------------------
    // Tiled GEMM Main Loop
    // -------------------------------------------------------------------------
    LOOP_TILE_M: for (int m_off = 0; m_off < M; m_off += TILE_M) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_TRIPS_M avg=TYP_TRIPS_M
        int tile_m = (m_off + TILE_M > M) ? (M - m_off) : TILE_M;

        LOOP_TILE_N: for (int n_off = 0; n_off < N; n_off += TILE_N) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_TRIPS_N avg=TYP_TRIPS_N
            int tile_n = (n_off + TILE_N > N) ? (N - n_off) : TILE_N;

            ZERO_C_ROW: for (int i = 0; i < TILE_M; i++) {
#pragma HLS PIPELINE II=1
                ZERO_C_COL: for (int j = 0; j < TILE_N; j++) {
#pragma HLS UNROLL
                    local_C[i][j] = (accum_t)0;
                }
            }

            LOOP_TILE_K: for (int k_off = 0; k_off < K; k_off += TILE_K) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_TRIPS_K avg=TYP_TRIPS_K
#pragma HLS DATAFLOW
                int tile_k = (k_off + TILE_K > K) ? (K - k_off) : TILE_K;

                load_A_tile(A,       local_A, m_off, k_off, M, K, tile_m, tile_k);
                load_B_tile(B_cache, local_B, k_off, n_off, K, N, tile_k, tile_n);
                compute_tile(local_A, local_B, local_C);
            }

            if (use_bias)
                load_bias_tile(bias, local_bias, n_off, N, tile_n);

            activate_store_tile_C(C, local_C, local_bias,
                                  m_off, n_off, M, N,
                                  tile_m, tile_n,
                                  scale_in, scale_w, scale_out,
                                  use_bias, use_relu, use_gelu);
        }
    }
}
} // extern "C"
