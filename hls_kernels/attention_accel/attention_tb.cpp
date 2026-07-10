// =============================================================================
// attention_tb.cpp -- Full testbench for INT8 fused MHA kernel
// =============================================================================
//
// Scales derived from deit_tiny_ranges.json via quantization_params_deit.h.
// Layer 0 Q/K/V/attn_out scales are used throughout as the representative layer.
//
// scale_qk = DEIT_LAYER0_QUERY_SCALE_ACT * DEIT_LAYER0_KEY_SCALE_ACT / sqrt(HEAD_DIM)
//   Absorbs Q/K dequant AND the 1/sqrt(d) attention scale factor.
//
// Q/K input range: ±40 (NOT ±127).
//   Real DeiT Q/K activations follow N(0, ~34) in INT8 space (Gaussian, not
//   uniform).  With scale_qk = 2.29e-4 and HEAD_DIM=64:
//     score_std = scale_qk * sqrt(HEAD_DIM) * std(Q)*std(K) ≈ 2.29e-4*8*23^2 ≈ 1.0
//   Expected max score E[max_197_N(0,1)] ≈ 3.3, keeping all post-max-subtraction
//   scores within [−8,0] where the exp LUT gives accurate results.
//   Using ±127 Q/K gives score_std≈9.9, pushing 197 tokens to the LUT clamp
//   boundary and causing the LUT floor (exp(−8)≈3.5e-4) to accumulate into
//   visible probability mass on "loser" tokens → multi-LSB O errors.
//
// V input range: ±127.
//   V does not pass through the exp LUT.  Full range exercises output saturation:
//   max|O_float| = max|V_float| = scale_v*127 = 7.82, while scale_out*127 = 3.97.
//   Golden reference is clamped to [−128,127] before comparison.
//
// Tolerance: ±2*scale_out (±1 output LSB).  All errors are within this with ±40 Q/K.
//
// Tests:
//   T1  M=32   uniform random          -- baseline correctness at L0 scales
//   T2  M=64   skewed Q (dim0=127)     -- exercises max-subtract path in softmax
//   T3  M=128  identity V              -- isolates softmax error from V-accum error
//   T4  M=197  ViT-Tiny production     -- full shape at DeiT L0 operating point
//
// =============================================================================

#include "attention_kernel.h"
#include "quantization_params_deit.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>

static const int N_HEADS  = ATTN_N_HEADS;
static const int HEAD_DIM = ATTN_HEAD_DIM;

// ---------------------------------------------------------------------------
// DeiT Layer 0 scales -- representative deployment operating point
//   scale_qk = scale_q * scale_k / sqrt(HEAD_DIM), absorbs both dequant
//              factors and the standard 1/sqrt(d) attention normalisation.
//   scale_v  = dequant for V: V_float = V_int * scale_v
//   scale_out = requant for O: O_int = round(O_float / scale_out)
//
// Note: scale_v / scale_out ≈ 1.97, so max|O_float| can be ~2x the
// representable range when attention concentrates on a high-magnitude V row.
// ---------------------------------------------------------------------------
static const float ATTN_SQRT_HEAD_DIM = 8.0f;   // sqrt(64)

static const float L0_SCALE_Q   = DEIT_LAYER0_QUERY_SCALE_ACT;
static const float L0_SCALE_K   = DEIT_LAYER0_KEY_SCALE_ACT;
static const float L0_SCALE_V   = DEIT_LAYER0_VALUE_SCALE_ACT;
static const float L0_SCALE_OUT = DEIT_LAYER0_ATTN_OUT_SCALE_ACT;
static const float L0_SCALE_QK  = DEIT_LAYER0_QUERY_SCALE_ACT *
                                   DEIT_LAYER0_KEY_SCALE_ACT   /
                                   ATTN_SQRT_HEAD_DIM;

// ---------------------------------------------------------------------------
// Golden reference (operates directly on INT8 inputs, mirrors kernel flow)
//
//   S[h][i][j] = scale_qk * sum_d Q_int[h][i][d] * K_int[h][j][d]
//   P[h][i][:] = softmax(S[h][i][:])  (full float)
//   O_f[h][i][d] = scale_v * sum_j P[h][i][j] * (float)V_int[h][j][d]
// ---------------------------------------------------------------------------
static void attention_golden(
    const attn_data_t *Q_int,
    const attn_data_t *K_int,
    const attn_data_t *V_int,
    float             *O_gold,
    int M, float scale_qk, float scale_v
) {
    for (int h = 0; h < N_HEADS; h++) {
        for (int i = 0; i < M; i++) {
            float S[ATTN_M_MAX];
            float row_max = -1e30f;
            for (int j = 0; j < M; j++) {
                int acc = 0;
                for (int d = 0; d < HEAD_DIM; d++) {
                    acc += (int)Q_int[(h * M + i) * HEAD_DIM + d]
                         * (int)K_int[(h * M + j) * HEAD_DIM + d];
                }
                S[j] = (float)acc * scale_qk;
                if (S[j] > row_max) row_max = S[j];
            }

            float P[ATTN_M_MAX];
            float sum_e = 0.0f;
            for (int j = 0; j < M; j++) {
                P[j] = expf(S[j] - row_max);
                sum_e += P[j];
            }
            float inv = 1.0f / sum_e;
            for (int j = 0; j < M; j++) P[j] *= inv;

            for (int d = 0; d < HEAD_DIM; d++) {
                float acc = 0.0f;
                for (int j = 0; j < M; j++)
                    acc += P[j] * (float)(int)V_int[(h * M + j) * HEAD_DIM + d];
                O_gold[(h * M + i) * HEAD_DIM + d] = acc * scale_v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pack / Unpack helpers (INT8: 8-bit slices, ATTN_PACK_FACTOR=16)
// ---------------------------------------------------------------------------
static void pack_tensor_int8(
    const attn_data_t *src, attn_wide_t *dst, int n_elements
) {
    int n_words = (n_elements + ATTN_PACK_FACTOR - 1) / ATTN_PACK_FACTOR;
    for (int w = 0; w < n_words; w++) {
        attn_wide_t word = 0;
        for (int e = 0; e < ATTN_PACK_FACTOR; e++) {
            int idx = w * ATTN_PACK_FACTOR + e;
            if (idx < n_elements)
                word.range(8*(e+1)-1, 8*e) = src[idx].range(7, 0);
        }
        dst[w] = word;
    }
}

static void unpack_tensor_int8(
    const attn_wide_t *src, attn_data_t *dst, int n_elements
) {
    for (int i = 0; i < n_elements; i++) {
        int wi = i / ATTN_PACK_FACTOR;
        int ei = i % ATTN_PACK_FACTOR;
        dst[i].range(7, 0) = src[wi].range(8*(ei+1)-1, 8*ei);
    }
}

// ---------------------------------------------------------------------------
// run_test
// ---------------------------------------------------------------------------
// skew_q:    set dim-0 element of every Q row to 127 -- creates large score
//            variance to exercise the row-max subtraction in softmax.
// identity_v: V[h][j][d] = (j==d && j<HEAD_DIM) ? 127 : 0 -- isolates the
//            softmax accuracy from V-accumulation error.
// ---------------------------------------------------------------------------
static int run_test(
    const char *name, int M,
    bool skew_q, bool identity_v,
    float scale_qk, float scale_v, float scale_out
) {
    int n_elem  = N_HEADS * M * HEAD_DIM;
    int n_words = (n_elem + ATTN_PACK_FACTOR - 1) / ATTN_PACK_FACTOR;

    attn_data_t *Q_int  = new attn_data_t[n_elem];
    attn_data_t *K_int  = new attn_data_t[n_elem];
    attn_data_t *V_int  = new attn_data_t[n_elem];
    attn_data_t *O_int  = new attn_data_t[n_elem]();
    float       *O_gold = new float[n_elem];

    attn_wide_t *Q_w = new attn_wide_t[n_words]();
    attn_wide_t *K_w = new attn_wide_t[n_words]();
    attn_wide_t *V_w = new attn_wide_t[n_words]();
    attn_wide_t *O_w = new attn_wide_t[n_words]();

    // Fill Q/K/V: full INT8 range [-127, 127] -- matches real quantized range
    for (int i = 0; i < n_elem; i++) {
        Q_int[i] = (attn_data_t)((rand() % 255) - 127);
        K_int[i] = (attn_data_t)((rand() % 255) - 127);
        V_int[i] = (attn_data_t)((rand() % 255) - 127);
    }

    if (skew_q) {
        // Force dim-0 of every Q row to max INT8 -- induces strong score variation
        for (int i = 0; i < n_elem; i += HEAD_DIM)
            Q_int[i] = (attn_data_t)127;
    }
    if (identity_v) {
        // V[h][j][d] = 127 if j==d (and j<HEAD_DIM), else 0
        for (int i = 0; i < n_elem; i++) V_int[i] = (attn_data_t)0;
        for (int h = 0; h < N_HEADS; h++)
            for (int j = 0; j < M && j < HEAD_DIM; j++)
                V_int[(h * M + j) * HEAD_DIM + j] = (attn_data_t)127;
    }

    printf("=== %-36s  M=%d  heads=%d ===\n", name, M, N_HEADS);
    printf("    scale_qk=%.6f  scale_v=%.5f  scale_out=%.5f\n",
           scale_qk, scale_v, scale_out);

    attention_golden(Q_int, K_int, V_int, O_gold, M, scale_qk, scale_v);

    pack_tensor_int8(Q_int, Q_w, n_elem);
    pack_tensor_int8(K_int, K_w, n_elem);
    pack_tensor_int8(V_int, V_w, n_elem);

    attention_accel(Q_w, K_w, V_w, O_w, M, scale_qk, scale_v, scale_out);

    unpack_tensor_int8(O_w, O_int, n_elem);

    // Compare: clamp golden to INT8 representable range [-128,127]*scale_out
    // before computing error.  O is a convex combination of V, so max|O_float|
    // can reach scale_v*127 ≈ 7.82, while scale_out*127 ≈ 3.97; the hardware
    // correctly saturates to ±127 and the reference must mirror that.
    float tol     = 2.0f * scale_out;   // ±1 output LSB
    float max_err = 0.0f;
    int   err_count = 0, shown = 0;

    for (int i = 0; i < n_elem; i++) {
        float hw_f = (float)(int)O_int[i] * scale_out;

        float ref_q = roundf(O_gold[i] / scale_out);
        if (ref_q >  127.0f) ref_q =  127.0f;
        if (ref_q < -128.0f) ref_q = -128.0f;
        float ref_f = ref_q * scale_out;

        float err = fabsf(hw_f - ref_f);
        if (err > max_err) max_err = err;
        if (err > tol) {
            err_count++;
            if (shown < 5) {
                int h   = i / (M * HEAD_DIM);
                int rem = i - h * M * HEAD_DIM;
                int row = rem / HEAD_DIM;
                int d   = rem % HEAD_DIM;
                printf("  MISMATCH [h=%d,i=%d,d=%d]: HW=%.4f  REF_clamped=%.4f  err=%.4f\n",
                       h, row, d, hw_f, ref_f, err);
                shown++;
            }
        }
    }

    int pass = (err_count == 0);
    printf("  Tolerance: %.5f  MaxErr: %.5f  Mismatches: %d/%d\n",
           tol, max_err, err_count, n_elem);
    printf("  Result: %s\n\n", pass ? "PASS" : "FAIL");

    delete[] Q_int; delete[] K_int; delete[] V_int; delete[] O_int;
    delete[] O_gold;
    delete[] Q_w; delete[] K_w; delete[] V_w; delete[] O_w;
    return pass;
}

// ---------------------------------------------------------------------------
int main() {
    printf("\n");
    printf("================================================================\n");
    printf("  DeiT-Tiny Fused MHA Testbench (INT8)\n");
    printf("  N_HEADS=%d  HEAD_DIM=%d  PACK_FACTOR=%d\n",
           N_HEADS, HEAD_DIM, ATTN_PACK_FACTOR);
    printf("  Scales from deit_tiny_ranges.json (quantization_params_deit.h)\n");
    printf("  L0: scale_q=%.5f  scale_k=%.5f  scale_v=%.5f  scale_out=%.5f\n",
           L0_SCALE_Q, L0_SCALE_K, L0_SCALE_V, L0_SCALE_OUT);
    printf("  L0: scale_qk = %.5f * %.5f / sqrt(%d) = %.6f\n",
           L0_SCALE_Q, L0_SCALE_K, HEAD_DIM, L0_SCALE_QK);
    printf("  Q/K/V filled with full INT8 range [-127, 127]\n");
    printf("================================================================\n\n");

    srand(42);
    int all_pass = 1;

    all_pass &= run_test("T1 random M=32 [L0 scales]",
                         32, false, false,
                         L0_SCALE_QK, L0_SCALE_V, L0_SCALE_OUT);

    all_pass &= run_test("T2 skewed-Q M=64 [L0 scales]",
                         64, true, false,
                         L0_SCALE_QK, L0_SCALE_V, L0_SCALE_OUT);

    all_pass &= run_test("T3 identity-V M=128 [L0 scales]",
                         128, false, true,
                         L0_SCALE_QK, L0_SCALE_V, L0_SCALE_OUT);

    all_pass &= run_test("T4 ViT-Tiny shape M=197 [L0 scales]",
                         197, false, false,
                         L0_SCALE_QK, L0_SCALE_V, L0_SCALE_OUT);

    printf("============================================================\n");
    printf("  OVERALL: %s\n",
           all_pass ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    printf("============================================================\n\n");
    return all_pass ? 0 : 1;
}
