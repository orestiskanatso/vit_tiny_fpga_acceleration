// =============================================================================
// attention_tb_cosim.cpp -- Minimal co-simulation testbench (INT8)
// =============================================================================
//
// USE THIS FOR: cosim_design only. csim should use attention_tb.cpp.
//
// Scales match attention_tb.cpp: DeiT Layer 0 values from
// quantization_params_deit.h.  Restricted Q/K input range [-10,10] and V
// range [-20,20] keep outputs within scale_out range so the comparison does
// not require clamping, making the single-test pass/fail unambiguous.
//
// Single test: M=32, 3 heads, HEAD_DIM=64. Static AXI buffers (avoids
// dynamic allocation that can cause Windows co-sim SIGSEGV).
//
// =============================================================================

#include "attention_kernel.h"
#include "quantization_params_deit.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define COSIM_M     32
#define DEPTH_AXI   3072   // must match depth= in INTERFACE pragmas

static attn_wide_t Q_wide[DEPTH_AXI];
static attn_wide_t K_wide[DEPTH_AXI];
static attn_wide_t V_wide[DEPTH_AXI];
static attn_wide_t O_wide[DEPTH_AXI];

#define COSIM_ELEMS (ATTN_N_HEADS * COSIM_M * ATTN_HEAD_DIM)

static attn_data_t Q_int[COSIM_ELEMS];
static attn_data_t K_int[COSIM_ELEMS];
static attn_data_t V_int[COSIM_ELEMS];
static attn_data_t O_int[COSIM_ELEMS];

static float Q_f[COSIM_ELEMS];
static float K_f[COSIM_ELEMS];
static float V_f[COSIM_ELEMS];
static float O_gold[COSIM_ELEMS];

// ---------------------------------------------------------------------------
// DeiT Layer 0 scales -- must stay in sync with attention_tb.cpp
// ---------------------------------------------------------------------------
static const float SCALE_Q   = DEIT_LAYER0_QUERY_SCALE_ACT;
static const float SCALE_K   = DEIT_LAYER0_KEY_SCALE_ACT;
static const float SCALE_V   = DEIT_LAYER0_VALUE_SCALE_ACT;
static const float SCALE_OUT = DEIT_LAYER0_ATTN_OUT_SCALE_ACT;
// scale_qk absorbs Q/K dequant and 1/sqrt(HEAD_DIM)
static const float SCALE_QK  = DEIT_LAYER0_QUERY_SCALE_ACT *
                                DEIT_LAYER0_KEY_SCALE_ACT   / 8.0f;

// ---------------------------------------------------------------------------
// Minimal golden reference (dequantized float, mirrors kernel computation)
// ---------------------------------------------------------------------------
static void attention_golden_min(int M) {
    for (int h = 0; h < ATTN_N_HEADS; h++) {
        for (int i = 0; i < M; i++) {
            float S[ATTN_M_MAX];
            float row_max = -1e30f;
            for (int j = 0; j < M; j++) {
                float acc = 0.0f;
                for (int d = 0; d < ATTN_HEAD_DIM; d++) {
                    float q = Q_f[(h * M + i) * ATTN_HEAD_DIM + d];
                    float k = K_f[(h * M + j) * ATTN_HEAD_DIM + d];
                    acc += q * k;
                }
                // acc = Q_float.K_float; divide out elem scales, apply scale_qk
                S[j] = acc / (SCALE_Q * SCALE_K) * SCALE_QK;
                if (S[j] > row_max) row_max = S[j];
            }

            float P[ATTN_M_MAX];
            float sum_e = 0.0f;
            for (int j = 0; j < M; j++) {
                float e = expf(S[j] - row_max);
                P[j] = e;
                sum_e += e;
            }
            float inv = 1.0f / sum_e;
            for (int j = 0; j < M; j++) P[j] *= inv;

            for (int d = 0; d < ATTN_HEAD_DIM; d++) {
                float acc = 0.0f;
                for (int j = 0; j < M; j++)
                    acc += P[j] * V_f[(h * M + j) * ATTN_HEAD_DIM + d];
                O_gold[(h * M + i) * ATTN_HEAD_DIM + d] = acc;
            }
        }
    }
}

int main() {
    printf("\n============================================\n");
    printf("  Attention Co-Sim Testbench (INT8, minimal)\n");
    printf("  N_HEADS=%d  HEAD_DIM=%d  M=%d\n",
           ATTN_N_HEADS, ATTN_HEAD_DIM, COSIM_M);
    printf("  scale_qk=%.6f  scale_v=%.5f  scale_out=%.5f\n",
           SCALE_QK, SCALE_V, SCALE_OUT);
    printf("============================================\n\n");

    srand(42);

    // Restricted input range: Q/K in [-10,10], V in [-20,20].
    // With real DeiT L0 scale_v = 7.82/127 and V_int ≤ 20:
    //   max|O_float| ≤ 20 * scale_v = 1.23 << scale_out * 127 = 3.97
    // No saturation, so comparison is valid without clamping.
    for (int i = 0; i < COSIM_ELEMS; i++) {
        int qi = (rand() % 21) - 10;
        int ki = (rand() % 21) - 10;
        int vi = (rand() % 41) - 20;
        Q_int[i] = (attn_data_t)qi;
        K_int[i] = (attn_data_t)ki;
        V_int[i] = (attn_data_t)vi;
        Q_f[i]   = (float)qi * SCALE_Q;
        K_f[i]   = (float)ki * SCALE_K;
        V_f[i]   = (float)vi * SCALE_V;
    }

    attention_golden_min(COSIM_M);

    // Pack into static AXI buffers (8-bit slices, PACK_FACTOR=16)
    int n_words = (COSIM_ELEMS + ATTN_PACK_FACTOR - 1) / ATTN_PACK_FACTOR;
    for (int w = 0; w < n_words; w++) {
        attn_wide_t qw = 0, kw = 0, vw = 0;
        for (int e = 0; e < ATTN_PACK_FACTOR; e++) {
            int idx = w * ATTN_PACK_FACTOR + e;
            if (idx < COSIM_ELEMS) {
                qw.range(8*(e+1)-1, 8*e) = Q_int[idx].range(7, 0);
                kw.range(8*(e+1)-1, 8*e) = K_int[idx].range(7, 0);
                vw.range(8*(e+1)-1, 8*e) = V_int[idx].range(7, 0);
            }
        }
        Q_wide[w] = qw;
        K_wide[w] = kw;
        V_wide[w] = vw;
    }

    // *** SINGLE kernel call ***
    attention_accel(Q_wide, K_wide, V_wide, O_wide, COSIM_M,
                    SCALE_QK, SCALE_V, SCALE_OUT);

    // Unpack
    for (int i = 0; i < COSIM_ELEMS; i++) {
        int wi = i / ATTN_PACK_FACTOR;
        int ei = i % ATTN_PACK_FACTOR;
        O_int[i].range(7, 0) = O_wide[wi].range(8*(ei+1)-1, 8*ei);
    }

    float tol     = 2.0f * SCALE_OUT;
    float max_err = 0.0f;
    int   err_count = 0;

    for (int i = 0; i < COSIM_ELEMS; i++) {
        float hw  = (float)(int)O_int[i] * SCALE_OUT;
        float ref = O_gold[i];   // V restricted so no saturation
        float err = fabsf(hw - ref);
        if (err > max_err) max_err = err;
        if (err > tol) err_count++;
    }

    printf("  Tolerance: %.5f  Max error: %.6f\n", tol, max_err);
    printf("  Mismatches: %d / %d\n", err_count, COSIM_ELEMS);
    int pass = (err_count == 0);
    printf("\n  COSIM: %s\n\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
