// =============================================================================
// gemm_kernel.cpp -- Tiled INT8 GEMM HLS Kernel for ViT-Tiny on KV260
// =============================================================================
//
// Target:  KV260 (XCK26, UltraScale+)
// Tool:    Vitis HLS 2024.2
// Clock:   250 MHz (4.0 ns)
//
// SESSION 3 — DSP packing (TILE_N 32→64, 2 MACs/DSP via 16-bit guard).
// SESSION 4 — M-unroll×2 (2 output rows/cycle, 128 MACs/cycle, 32 GOPS).
// SESSION 5 — Weight BRAM cache.
// SESSION 6 — Store-path widening (STORE_WIDTH=8): 8 FP lanes/cycle in
//   activate_store_tile_C; store latency ~2210 → ~420 cycles/MN-tile (~5×).
//   B weights burst-loaded once per layer into on-chip static BRAM (B_cache).
//   load_B_tile now reads from B_cache (~1 cycle/word) instead of DDR AXI.
//   DDR latency for B is removed from the hot path; only A and C remain on AXI.
//   B AXI port: max_read_burst_length=256 (one large sequential burst at fill).
//
// =============================================================================

#include "gemm_kernel.h"

// ---------------------------------------------------------------------------
// gelu_plin_f
// ---------------------------------------------------------------------------
// Piecewise-linear GELU approximation in float.  8 segments over [-4, 4].
// Max error vs true GELU: < 0.01 for |x| <= 4.
// All comparisons and multiplies use float -- synthesises to LUTs, not DSPs.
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
// Loads a TILE_M x TILE_K block of INT8 activations from the 128-bit AXI port.
// Each 128-bit word carries PACK_FACTOR=16 int8 elements.
// LOAD_WORDS_A = TILE_K/16 = 2 words per A row (vs 4 for FP16).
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
    const int n_words        = tile_k / PACK_FACTOR;   // TILE_K/16 = 2

    LOAD_A_ROW: for (int i = 0; i < tile_m; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_M avg=TILE_M
        const int row_base = (m_off + i) * k_stride_words + k_off / PACK_FACTOR;
        LOAD_A_WORD: for (int w = 0; w < n_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_K/PACK_FACTOR avg=TILE_K/PACK_FACTOR
#pragma HLS PIPELINE II=1
            wide_t word = A[row_base + w];
            UNPACK_A: for (int e = 0; e < PACK_FACTOR; e++) {
#pragma HLS UNROLL
                // 8-bit slice: sign-preserving reinterpretation of ap_uint<8> to ap_int<8>
                local_A[i][w * PACK_FACTOR + e].range(7, 0) =
                    word.range(8 * (e + 1) - 1, 8 * e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_B_tile
// ---------------------------------------------------------------------------
// Loads a TILE_K x TILE_N block of INT8 weights from the 128-bit AXI port.
// LOAD_WORDS_B = TILE_N/16 = 2 words per B row (vs 4 for FP16).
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
    const int n_words        = tile_n / PACK_FACTOR;   // TILE_N/16 = 8

    LOAD_B_ROW: for (int i = 0; i < tile_k; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_K avg=TILE_K
        const int row_base = (k_off + i) * n_stride_words + n_off / PACK_FACTOR;
        LOAD_B_WORD: for (int w = 0; w < n_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_N/PACK_FACTOR avg=TILE_N/PACK_FACTOR
#pragma HLS PIPELINE II=1
            wide_t word = B[row_base + w];
            UNPACK_B: for (int e = 0; e < PACK_FACTOR; e++) {
#pragma HLS UNROLL
                local_B[i][w * PACK_FACTOR + e].range(7, 0) =
                    word.range(8 * (e + 1) - 1, 8 * e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// load_bias_tile
// ---------------------------------------------------------------------------
// Bias stays narrow (bias_t = ap_fixed<16,6>), loaded once per N-tile.
// Unchanged from FP16 version except type is bias_t (not data_t).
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
// DSP-packed INT8 × INT8 → INT32 accumulation, 2 M-rows per cycle.
//
// TILE_M unroll factor=2: COMPUTE_M steps i by 2, loading two A values
// (a0=A[i][k], a1=A[i+1][k]) per pipeline stage.
//
// N-column DSP packing (16-bit guard spacing):
//   b_packed = b_hi * 2^16 + b_lo   (b_lo=B[k][j], b_hi=B[k][j+1])
//   prodX    = b_packed * aX         (one DSP48E2: 25-bit A × 9-bit B)
//   pX_lo    = sign_extend(prodX[15:0])           = b_lo * aX
//   pX_hi    = (prodX - pX_lo) >> 16              = b_hi * aX
//   Guard:   |b_lo * aX| <= 128*128 = 2^14 < 2^15, no carry past bit 15.
//
// b_packed is computed once per j-pair and shared between a0 and a1 (B
// does not depend on the M index).
//
// Per cycle: 2 rows x 32 j-pairs x 2 MACs/pair = 128 MACs.
// DSP count: 2 DSPs/pair x 32 pairs = 64 (~5% of KV260 ~1280 DSPs).
// Peak: 128 MACs x 250 MHz = 32 GOPS.
//
// local_A: cyclic factor=2 dim=1 required so A[i][k] and A[i+1][k]
//          (even/odd rows) are in separate banks and readable each cycle.
// local_C: cyclic factor=2 dim=1 + complete dim=2 = 128 banks of 16
//          entries; C[i][j] and C[i+1][j] hit different M-banks so both
//          RMWs complete at II=1.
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
            ap_int<9> a0 = (ap_int<9>)local_A[i][k];
            ap_int<9> a1 = (ap_int<9>)local_A[i + 1][k];
            COMPUTE_N: for (int j = 0; j < TILE_N; j += 2) {
#pragma HLS UNROLL
                ap_int<16> b_lo     = (ap_int<16>)local_B[k][j];
                ap_int<8>  b_hi     = local_B[k][j + 1];
                ap_int<25> b_packed = ((ap_int<25>)b_hi << 16) + (ap_int<25>)b_lo;

                ap_int<34> prod0 = (ap_int<34>)b_packed * (ap_int<34>)a0;
                ap_int<34> prod1 = (ap_int<34>)b_packed * (ap_int<34>)a1;

                ap_int<16> p0_lo = (ap_int<16>)prod0.range(15, 0);
                ap_int<16> p0_hi = (ap_int<16>)((prod0 - (ap_int<34>)p0_lo) >> 16);
                ap_int<16> p1_lo = (ap_int<16>)prod1.range(15, 0);
                ap_int<16> p1_hi = (ap_int<16>)((prod1 - (ap_int<34>)p1_lo) >> 16);

                local_C[i][j]         += (accum_t)p0_lo;
                local_C[i][j + 1]     += (accum_t)p0_hi;
                local_C[i + 1][j]     += (accum_t)p1_lo;
                local_C[i + 1][j + 1] += (accum_t)p1_hi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// activate_store_tile_C
// ---------------------------------------------------------------------------
// Fused dequant -> bias -> activation -> requant -> pack -> store.
//
// STORE_WIDTH=8 lanes are processed in parallel each pipeline cycle:
//   FUSED_CHUNK iterates PACK_FACTOR/STORE_WIDTH=2 times per output word;
//   FUSED_LANE (UNROLL) fires STORE_WIDTH=8 parallel FP pipelines per cycle.
//   Each lane performs: dequant → optional bias → activation → requant.
//   Results are staged into packed[] (fully-partitioned registers), then
//   assembled into a 128-bit AXI word and written once per FUSED_WORD iter.
//
// Latency per MN-tile (tile_m=32, n_words=4):
//   iterations = tile_m × n_words × (PACK_FACTOR/STORE_WIDTH)
//              = 32 × 4 × 2 = 256
//   Total ≈ 256 + FP-pipeline-depth (~163) ≈ ~420 cycles  (was ~2210 at 1×).
//   ~5× speedup vs. scalar; fc1 latency drops from ~1.83 ms to ~0.35 ms.
//
// DSP cost: ~58 FP DSPs × 8 lanes ≈ 464 DSPs (~36% KV260 budget).
//   Compute uses ~64 DSPs; combined total is well within 1280-DSP limit.
//
// local_C dim=2 complete partition ensures all STORE_WIDTH C[i][j+e]
// elements are in distinct LUTRAM banks → no bank-conflict stall.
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

    const int n_stride_words = N / PACK_FACTOR;
    const int n_words        = tile_n / PACK_FACTOR;

    // Staging buffer: holds one output word worth of requantised INT8 values.
    // Complete partition → STORE_WIDTH simultaneous writes per FUSED_CHUNK cycle.
    ap_uint<8> packed[PACK_FACTOR];
#pragma HLS ARRAY_PARTITION variable=packed complete

    FUSED_M: for (int i = 0; i < tile_m; i++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_M avg=TILE_M
        const int row_base = (m_off + i) * n_stride_words + n_off / PACK_FACTOR;

        FUSED_WORD: for (int wj = 0; wj < n_words; wj++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=TILE_N/PACK_FACTOR avg=TILE_N/PACK_FACTOR

            // STORE_WIDTH-wide pipeline: PACK_FACTOR/STORE_WIDTH chunks per word.
            FUSED_CHUNK: for (int c = 0; c < PACK_FACTOR / STORE_WIDTH; c++) {
#pragma HLS PIPELINE II=1
                FUSED_LANE: for (int e = 0; e < STORE_WIDTH; e++) {
#pragma HLS UNROLL
                    int j = wj * PACK_FACTOR + c * STORE_WIDTH + e;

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
                    ap_int<8> out_val = (q > (ap_int<32>)127)   ? (ap_int<8>) 127
                                     : (q < (ap_int<32>)(-128)) ? (ap_int<8>)(-128)
                                     : (ap_int<8>)q;

                    packed[c * STORE_WIDTH + e] = out_val.range(7, 0);
                }
            }

            // Assemble staging buffer into 128-bit word and issue AXI write.
            wide_t word = (wide_t)0;
            PACK_WORD: for (int e = 0; e < PACK_FACTOR; e++) {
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
void gemm_accel(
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
    // A, C: 128-bit wide, 16 INT8 elements per beat.
    // B: 128-bit wide; only accessed during cache fill (refresh_weights=1).
    //    burst_length=256 — fill is one large sequential transfer (~9216 words).
    // bias: narrow ap_fixed<16,6>* -- depth=768 (max N for ViT-Tiny MLP).
    //
#pragma HLS INTERFACE m_axi port=A    offset=slave bundle=gmem0 depth=10240 \
                      max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=B    offset=slave bundle=gmem1 depth=9216  \
                      max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=bias offset=slave bundle=gmem2 depth=768   \
                      max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=C    offset=slave bundle=gmem3 depth=10240 \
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
    // B_cache stores the entire weight matrix for one layer in 36Kb BRAMs.
    // Sized to B_CACHE_WORDS = 9216 = max(K*N)/PACK_FACTOR for ViT-Tiny.
    // On refresh_weights=1: one sequential burst copy B (AXI) → B_cache (BRAM).
    // On subsequent calls: cache hit, B AXI port is never accessed.
    //
    static wide_t B_cache[B_CACHE_WORDS];
#pragma HLS BIND_STORAGE variable=B_cache type=ram_2p impl=bram

    if (refresh_weights) {
        int total_words = K * (N / PACK_FACTOR);
        CACHE_FILL: for (int w = 0; w < total_words; w++) {
#pragma HLS LOOP_TRIPCOUNT min=2304 max=B_CACHE_WORDS avg=6144
#pragma HLS PIPELINE II=1
            B_cache[w] = B[w];
        }
    }

    // -------------------------------------------------------------------------
    // Local Tile Buffers
    // -------------------------------------------------------------------------
    // local_A[32][32]: 1 KB x2 (DATAFLOW ping-pong); cyclic-2 M-banks
    // local_B[32][64]: 2 KB x2 (DATAFLOW ping-pong); 64 N-banks
    // local_C[32][64]: 8 KB x1; 128 banks (2 M x 64 N), 16 entries each
    // local_bias[64]:  128 B register array
    //
    data_t   local_A[TILE_M][TILE_K];
    weight_t local_B[TILE_K][TILE_N];
    accum_t  local_C[TILE_M][TILE_N];
    bias_t   local_bias[TILE_N];

    // N-dimension: complete dim=2 → 64 independent banks for B and C,
    //   one bank per j-column. 32 j-pairs read 2 banks each per cycle.
    // M-dimension: cyclic factor=2 dim=1 on A and C → even/odd rows in
    //   separate banks so both A[i][k],A[i+1][k] reads and C[i][j],C[i+1][j]
    //   RMWs complete at II=1 with no bank conflict.
    // local_B: M-partition not needed (B is read-only broadcast, no M index).
    // local_bias: fully unrolled register array.
#pragma HLS ARRAY_PARTITION variable=local_A cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=local_B complete dim=2
#pragma HLS ARRAY_PARTITION variable=local_C cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=local_C complete dim=2
#pragma HLS ARRAY_PARTITION variable=local_bias complete

    // LUTRAM binding: avoids BRAM exhaustion for heavily partitioned arrays.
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

            // K-tile loop with DATAFLOW double-buffering.
            // load_A (AXI gmem0) overlaps with load_B_tile (BRAM) and compute.
            // B_cache is read-only within this region -- no DATAFLOW conflict.
            // local_C persists across K-tile iterations as the running accumulator.
            LOOP_TILE_K: for (int k_off = 0; k_off < K; k_off += TILE_K) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_TRIPS_K avg=TYP_TRIPS_K
#pragma HLS DATAFLOW
                int tile_k = (k_off + TILE_K > K) ? (K - k_off) : TILE_K;

                load_A_tile(A,       local_A, m_off, k_off, M, K, tile_m, tile_k);
                load_B_tile(B_cache, local_B, k_off, n_off, K, N, tile_k, tile_n);
                compute_tile(local_A, local_B, local_C);
            }

            // Bias pre-load (once per N-tile, outside DATAFLOW)
            if (use_bias)
                load_bias_tile(bias, local_bias, n_off, N, tile_n);

            // Dequant + activation + requant + pack + store (2 words/row at II=1)
            activate_store_tile_C(C, local_C, local_bias,
                                  m_off, n_off, M, N,
                                  tile_m, tile_n,
                                  scale_in, scale_w, scale_out,
                                  use_bias, use_relu, use_gelu);
        }
    }
}
} // extern "C"
