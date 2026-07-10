// =============================================================================
// gemm_tb_int4.cpp -- Full testbench for DeiT-Tiny GEMM Kernel (INT4)
// =============================================================================
//
// Tests the INT4 quantized GEMM kernel (gemm_accel_int4).
// INT4 range: [-7, 7] (avoids ±8 to prevent worst-case DSP slot overflow).
// Output is INT8; tolerance ±2 * scale_out (±1 output LSB, accounts for
// requant rounding).
//
// Coverage (all use DeiT layer 0 scales):
//   1. Small 4x32     -- edge case (M<TILE_M, N=K=32)          [L0 Q-proj scales]
//   2. Medium 32x32   -- single tile                            [L0 attn-out scales]
//   3. QKV projection -- (197x192)x(192x576), bias             [L0 V-proj scales]
//   4. Output proj    -- (197x192)x(192x192), bias             [L0 attn-out scales]
//   5. MLP fc1        -- (197x192)x(192x768), bias+GELU        [L0 fc1 scales]
//   6. MLP fc2        -- (197x768)x(768x192), bias             [L0 fc2 scales]
//
// Padding: N and K padded to multiples of PACK_FACTOR=32.
// =============================================================================

#include "gemm_kernel_int4.h"
#include "quantization_params_deit.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>

// ---------------------------------------------------------------------------
// Piecewise-linear GELU reference (matches kernel gelu_plin_f)
// ---------------------------------------------------------------------------
static float gelu_plin_ref(float x) {
    if (x <= -4.0f) return 0.0f;
    if (x >=  4.0f) return x;
    float r;
    if      (x < -3.0f) r =  0.0f     + (-0.04554f) * (x + 4.0f);
    else if (x < -2.0f) r =  0.0f     + (-0.04554f) * (x + 3.0f);
    else if (x < -1.0f) r = -0.04554f + (-0.11312f) * (x + 2.0f);
    else if (x <  0.0f) r = -0.15866f + ( 0.15866f) * (x + 1.0f);
    else if (x <  1.0f) r =  0.0f     + ( 0.84134f) *  x;
    else if (x <  2.0f) r =  0.84134f + ( 1.11312f) * (x - 1.0f);
    else if (x <  3.0f) r =  1.95446f + ( 1.03940f) * (x - 2.0f);
    else                r =  2.99386f + ( 1.00614f) * (x - 3.0f);
    return r;
}

// ---------------------------------------------------------------------------
// Float golden reference (unpadded dimensions)
// ---------------------------------------------------------------------------
static void gemm_golden(
    const float *A, const float *B, const float *bias, float *C,
    int M, int N, int K, int use_bias, int use_relu, int use_gelu
) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[i * K + k] * B[k * N + j];
            if (use_bias) sum += bias[j];
            if (use_gelu)       sum = gelu_plin_ref(sum);
            else if (use_relu)  sum = (sum < 0.0f) ? 0.0f : sum;
            C[i * N + j] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Pack helpers (INT4: 4-bit slices, PACK_FACTOR=32 per 128-bit word)
// ---------------------------------------------------------------------------
static wide_t* pack_words_int4(const data_t* src, int n_elements) {
    int n_words = (n_elements + PACK_FACTOR - 1) / PACK_FACTOR;
    wide_t* dst = new wide_t[n_words]();
    for (int i = 0; i < n_elements; i++) {
        int wi = i / PACK_FACTOR;
        int ei = i % PACK_FACTOR;
        dst[wi].range(4 * (ei + 1) - 1, 4 * ei) = src[i].range(3, 0);
    }
    return dst;
}

static wide_t* pack_words_int4_w(const weight_t* src, int n_elements) {
    int n_words = (n_elements + PACK_FACTOR - 1) / PACK_FACTOR;
    wide_t* dst = new wide_t[n_words]();
    for (int i = 0; i < n_elements; i++) {
        int wi = i / PACK_FACTOR;
        int ei = i % PACK_FACTOR;
        dst[wi].range(4 * (ei + 1) - 1, 4 * ei) = src[i].range(3, 0);
    }
    return dst;
}

// Unpack INT8 output (PACK_FACTOR_C=16 per 128-bit word)
static void unpack_words_int8(const wide_t* src, out_t* dst, int n_elements) {
    for (int i = 0; i < n_elements; i++) {
        int wi = i / PACK_FACTOR_C;
        int ei = i % PACK_FACTOR_C;
        dst[i].range(7, 0) = src[wi].range(8 * (ei + 1) - 1, 8 * ei);
    }
}

// ---------------------------------------------------------------------------
// test_gemm_int4
// ---------------------------------------------------------------------------
// N_act / K_act: actual dimensions.  Padded to next multiple of PACK_FACTOR=32.
// INT4 fill range: [-7, 7] (avoids ±8 corner case to keep all products within
// signed 7-bit budget, preventing any chance of DSP slot overflow).
// Comparison: dequantize HW INT8 output with scale_out, compare to float
// reference (requant-clamped). Tolerance = 2 * scale_out.
// ---------------------------------------------------------------------------
static int test_gemm_int4(
    const char *name,
    int M, int N_act, int K_act,
    float scale_in, float scale_w, float scale_out,
    int use_bias, int use_relu, int use_gelu = 0
) {
    // Pad N and K to multiples of PACK_FACTOR=32 (INT4 input packing)
    // C output uses PACK_FACTOR_C=16 (INT8) -- pad N to mult of 16 is also needed.
    // LCM(32, 16) = 32, so padding N to mult of 32 covers both.
    int N_pad = ((N_act + PACK_FACTOR - 1) / PACK_FACTOR) * PACK_FACTOR;
    int K_pad = ((K_act + PACK_FACTOR - 1) / PACK_FACTOR) * PACK_FACTOR;

    printf("=== %-36s  M=%d N=%d(->%d) K=%d(->%d) bias=%d relu=%d gelu=%d ===\n",
           name, M, N_act, N_pad, K_act, K_pad, use_bias, use_relu, use_gelu);
    printf("    scale_in=%.5f  scale_w=%.5f  scale_out=%.5f\n",
           scale_in, scale_w, scale_out);

    // Float buffers for golden reference (unpadded)
    float *A_f    = new float[M * K_act]();
    float *B_f    = new float[K_act * N_act]();
    float *bias_f = new float[N_act]();
    float *C_gold = new float[M * N_act]();

    // INT4 buffers (padded -- zeros fill pad region)
    data_t   *A_hw    = new data_t  [M * K_pad]();
    weight_t *B_hw    = new weight_t[K_pad * N_pad]();
    bias_t   *bias_hw = new bias_t  [N_pad]();
    out_t    *C_hw    = new out_t   [M * N_pad]();

    srand(42);

    // Fill A: INT4 range [-7, 7] (avoids ±8 extreme to keep all DSP slot products
    // within 7-bit signed range: max|a*b| = 7*7 = 49 < 64 worst-case = 8*8)
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K_act; k++) {
            int raw = (rand() % 15) - 7;   // [-7, 7]
            A_hw[i * K_pad + k] = (data_t)raw;
            A_f [i * K_act + k] = (float)raw * scale_in;
        }
    }

    // Fill B: INT4 range [-7, 7]
    for (int k = 0; k < K_act; k++) {
        for (int j = 0; j < N_act; j++) {
            int raw = (rand() % 15) - 7;   // [-7, 7]
            B_hw[k * N_pad + j] = (weight_t)raw;
            B_f [k * N_act + j] = (float)raw * scale_w;
        }
    }

    // Fill bias: same small float range as INT8 TB
    for (int j = 0; j < N_act; j++) {
        float raw  = ((float)(rand() % 201) - 100) * 0.001f;   // [-0.1, 0.1]
        bias_hw[j] = (bias_t)raw;
        bias_f [j] = (float)(bias_t)raw;
    }

    // Golden reference
    gemm_golden(A_f, B_f, bias_f, C_gold, M, N_act, K_act,
                use_bias, use_relu, use_gelu);

    // Pack and call kernel
    wide_t *A_wide = pack_words_int4  (A_hw, M * K_pad);
    wide_t *B_wide = pack_words_int4_w(B_hw, K_pad * N_pad);
    // C output: INT8 packing, 16 per word
    int C_words    = M * N_pad / PACK_FACTOR_C;
    wide_t *C_wide = new wide_t[C_words]();

    gemm_accel_int4(A_wide, B_wide, bias_hw, C_wide,
                    M, N_pad, K_pad,
                    scale_in, scale_w, scale_out,
                    use_bias, use_relu, use_gelu,
                    /*refresh_weights=*/1);

    unpack_words_int8(C_wide, C_hw, M * N_pad);

    // Compare: dequantize HW INT8 output and compare to requant-clamped reference.
    float tol     = 2.0f * scale_out;
    float max_err = 0.0f;
    double sum_err = 0.0;
    int err_count  = 0;
    int total      = M * N_act;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N_act; j++) {
            float hw_f  = (float)C_hw[i * N_pad + j] * scale_out;

            // Requant-clamp reference to INT8 range (matches HW saturation)
            float ref_q = std::roundf(C_gold[i * N_act + j] / scale_out);
            if (ref_q >  127.0f) ref_q =  127.0f;
            if (ref_q < -128.0f) ref_q = -128.0f;
            float ref_f = ref_q * scale_out;

            float err = fabsf(hw_f - ref_f);
            sum_err += err;
            if (err > max_err) max_err = err;
            if (err > tol) {
                err_count++;
                if (err_count <= 5)
                    printf("  MISMATCH [%d,%d]: HW=%.4f  REF_clamped=%.4f  err=%.4f\n",
                           i, j, hw_f, ref_f, err);
            }
        }
    }

    printf("  Tolerance: %.4f  MaxErr: %.4f  MeanErr: %.4f  Mismatches: %d/%d\n",
           tol, max_err, (float)(sum_err / total), err_count, total);
    int pass = (err_count == 0);
    printf("  Result: %s\n\n", pass ? "PASS" : "FAIL");

    delete[] A_f; delete[] B_f; delete[] bias_f; delete[] C_gold;
    delete[] A_hw; delete[] B_hw; delete[] bias_hw; delete[] C_hw;
    delete[] A_wide; delete[] B_wide; delete[] C_wide;

    return pass;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main() {
    printf("\n");
    printf("================================================================\n");
    printf("  DeiT-Tiny GEMM Kernel Testbench (INT4)\n");
    printf("  AXI input:  128-bit packed (PACK_FACTOR=%d INT4)\n", PACK_FACTOR);
    printf("  AXI output: 128-bit packed (PACK_FACTOR_C=%d INT8)\n", PACK_FACTOR_C);
    printf("  Tile:  %d x %d x %d  (TILE_M x TILE_N x TILE_K)\n",
           TILE_M, TILE_N, TILE_K);
    printf("  Scales from deit_tiny_ranges.json (quantization_params_deit.h)\n");
    printf("  A/B filled with INT4 range [-7, 7]\n");
    printf("================================================================\n\n");

    int all_pass = 1;

    // Test 1: Small edge case (N=K=32 = 1 PACK_FACTOR)
    all_pass &= test_gemm_int4("Small 4x32 [L0 Q-proj]",
                                4, 32, 32,
                                DEIT_LAYER0_QKV_SCALE_IN,
                                DEIT_LAYER0_QUERY_SCALE_W,
                                DEIT_LAYER0_QUERY_SCALE_ACT,
                                /*use_bias=*/1, /*use_relu=*/0);

    // Test 2: Single full tile (32x32)
    all_pass &= test_gemm_int4("Medium 32x32 [L0 attn-out]",
                                32, 32, 32,
                                DEIT_LAYER0_VALUE_SCALE_ACT,
                                DEIT_LAYER0_ATTN_OUT_SCALE_W,
                                DEIT_LAYER0_ATTN_OUT_SCALE_ACT,
                                /*use_bias=*/1, /*use_relu=*/0);

    // Test 3: QKV projection (N=576=3*192, K=192)
    all_pass &= test_gemm_int4("QKV Projection 197x576x192 [L0 V-proj]",
                                197, 576, 192,
                                DEIT_LAYER0_QKV_SCALE_IN,
                                DEIT_LAYER0_VALUE_SCALE_W,
                                DEIT_LAYER0_VALUE_SCALE_ACT,
                                /*use_bias=*/1, /*use_relu=*/0);

    // Test 4: Attention output projection
    all_pass &= test_gemm_int4("Output Projection 197x192x192 [L0 attn-out]",
                                197, 192, 192,
                                DEIT_LAYER0_VALUE_SCALE_ACT,
                                DEIT_LAYER0_ATTN_OUT_SCALE_W,
                                DEIT_LAYER0_ATTN_OUT_SCALE_ACT,
                                /*use_bias=*/1, /*use_relu=*/0);

    // Test 5: MLP fc1 with GELU
    all_pass &= test_gemm_int4("MLP fc1 GELU 197x768x192 [L0 fc1]",
                                197, 768, 192,
                                DEIT_LAYER0_FC1_SCALE_IN,
                                DEIT_LAYER0_FC1_SCALE_W,
                                DEIT_LAYER0_INTERMEDIATE_SCALE_ACT,
                                /*use_bias=*/1, /*use_relu=*/0, /*use_gelu=*/1);

    // Test 6: MLP fc2
    all_pass &= test_gemm_int4("MLP fc2 197x192x768 [L0 fc2]",
                                197, 192, 768,
                                DEIT_LAYER0_FC2_SCALE_IN,
                                DEIT_LAYER0_FC2_SCALE_W,
                                DEIT_LAYER0_OUTPUT_SCALE_ACT,
                                /*use_bias=*/1, /*use_relu=*/0);

    printf("============================================================\n");
    printf("  OVERALL: %s\n",
           all_pass ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    printf("============================================================\n\n");

    return all_pass ? 0 : 1;
}
