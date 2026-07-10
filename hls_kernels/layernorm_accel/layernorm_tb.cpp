// =============================================================================
// layernorm_tb.cpp -- Full testbench for DeiT-Tiny LayerNorm Kernel (INT8)
// =============================================================================
//
// scale_out values are derived from deit_tiny_ranges.json via
// quantization_params_deit.h.  Each test uses the actual LN output scale for
// its layer, replacing the previous hardcoded LN_SCALE_OUT = 1/127.
//
// X is filled with the full INT8 range [-127, 127] to match real quantized
// inputs.  Gamma is set to realistic DeiT values (no artificial /10 divisor).
//
// Coverage:
//   1. Small 4x32              -- edge case, L0 LN_before scale
//   2. L0 LN_before 197x192   -- standard production shape, small output scale
//   3. L0 LN_after  197x192   -- larger output scale (14.28/127)
//   4. L8 LN_after  197x192   -- worst-case output range (21.54/127)
//   5. Max-D 8x256             -- buffer overflow check, final LN scale
//
// =============================================================================

#include "layernorm_kernel.h"
#include "quantization_params_deit.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>

// ---------------------------------------------------------------------------
// Golden reference (float)
// The kernel computes normalization in integer space (scale cancels), then
// applies gamma/beta in float and requantizes.  Golden mirrors that behavior.
// ---------------------------------------------------------------------------
static void layernorm_golden(
    const float *X_int,       // input as float-cast int8 values (not scaled)
    const float *gamma,       // FP16 gamma (original float units)
    const float *beta,        // FP16 beta
    float *Y_float,           // float output (before requant)
    int M, int D, float eps
) {
    for (int i = 0; i < M; i++) {
        double sum = 0.0;
        for (int d = 0; d < D; d++) sum += X_int[i * D + d];
        double mean = sum / (double)D;

        double ssq = 0.0;
        for (int d = 0; d < D; d++) {
            double diff = X_int[i * D + d] - mean;
            ssq += diff * diff;
        }
        double var    = ssq / (double)D;
        double invstd = 1.0 / std::sqrt(var + (double)eps);

        for (int d = 0; d < D; d++) {
            double diff = X_int[i * D + d] - mean;
            Y_float[i * D + d] = (float)(diff * invstd * (double)gamma[d] + (double)beta[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// Pack / Unpack helpers (INT8: 8-bit slices, LN_PACK_FACTOR=16)
// ---------------------------------------------------------------------------
static ln_wide_t* pack_ln_words(const ln_data_t* src, int n_elements) {
    int n_words = (n_elements + LN_PACK_FACTOR - 1) / LN_PACK_FACTOR;
    ln_wide_t* dst = new ln_wide_t[n_words]();
    for (int i = 0; i < n_elements; i++) {
        int wi = i / LN_PACK_FACTOR;
        int ei = i % LN_PACK_FACTOR;
        dst[wi].range(8 * (ei + 1) - 1, 8 * ei) = src[i].range(7, 0);
    }
    return dst;
}

static void unpack_ln_words(const ln_wide_t* src, ln_data_t* dst, int n_elements) {
    for (int i = 0; i < n_elements; i++) {
        int wi = i / LN_PACK_FACTOR;
        int ei = i % LN_PACK_FACTOR;
        dst[i].range(7, 0) = src[wi].range(8 * (ei + 1) - 1, 8 * ei);
    }
}

// ---------------------------------------------------------------------------
// test_layernorm
// ---------------------------------------------------------------------------
// gamma_center: center value for random gamma generation (e.g. 1.0).
//   With X_int8 in [-127,127], std(X_int) ≈ 73.4, so normalized ≈ [-1.73,1.73].
//   Y_float = normalized * gamma ≈ [-gamma_center*1.73, +gamma_center*1.73].
//   scale_out must accommodate this range (all DeiT calibrated values do).
static int test_layernorm(
    const char *name,
    int M, int D,
    float scale_out,       // requant scale: Y_int = round(Y_float / scale_out)
    float gamma_center,    // center of random gamma values (realistic DeiT range)
    float beta_scale       // half-range for random beta values
) {
    printf("=== Test: %-36s  M=%d D=%d  scale_out=%.5f ===\n",
           name, M, D, scale_out);

    const float eps = 1e-5f;
    const float tol = 2.0f * scale_out;   // ±1 output LSB

    float *X_int_f = new float[M * D];
    float *g_f     = new float[D];
    float *b_f     = new float[D];
    float *Y_gold  = new float[M * D];

    ln_data_t   *X_hw = new ln_data_t  [M * D]();
    ln_affine_t *g_hw = new ln_affine_t[D]();
    ln_affine_t *b_hw = new ln_affine_t[D]();
    ln_data_t   *Y_hw = new ln_data_t  [M * D]();

    srand(42);

    // Fill X: full INT8 range [-127, 127] -- matches real quantized activation range
    for (int i = 0; i < M * D; i++) {
        int raw = (rand() % 255) - 127;   // [-127, 127]
        X_hw[i]    = (ln_data_t)raw;
        X_int_f[i] = (float)raw;
    }

    // Fill gamma: realistic DeiT values centered at gamma_center (no artificial scaling).
    // With scale_out derived from calibration, Y_float fits within INT8 after requant.
    for (int d = 0; d < D; d++) {
        float gr  = gamma_center + ((float)rand() / RAND_MAX - 0.5f) * 0.2f;
        g_hw[d] = (ln_affine_t)gr;
        g_f [d] = (float)(ln_affine_t)gr;

        float br  = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * beta_scale;
        b_hw[d] = (ln_affine_t)br;
        b_f [d] = (float)(ln_affine_t)br;
    }

    // Golden: same integer-space computation as the kernel
    layernorm_golden(X_int_f, g_f, b_f, Y_gold, M, D, eps);

    // Pack X and call kernel
    ln_wide_t *X_wide = pack_ln_words(X_hw, M * D);
    ln_wide_t *Y_wide = new ln_wide_t[M * D / LN_PACK_FACTOR]();

    layernorm_accel(X_wide, g_hw, b_hw, Y_wide, M, D, eps, scale_out);

    unpack_ln_words(Y_wide, Y_hw, M * D);

    // Compare: dequantize HW output and compare to float golden
    float max_err = 0.0f;
    double sum_err = 0.0;
    int err_count = 0, total = M * D;
    std::vector<float> all_errors(total);

    for (int i = 0; i < total; i++) {
        float hw_f  = (float)Y_hw[i] * scale_out;
        float ref_f = Y_gold[i];
        float err   = std::fabs(hw_f - ref_f);
        all_errors[i] = err;
        sum_err += err;
        if (err > max_err) max_err = err;
        if (err > tol) {
            err_count++;
            if (err_count <= 5)
                printf("  MISMATCH [row=%d, d=%d]: HW=%.5f REF=%.5f err=%.5f\n",
                       i / D, i % D, hw_f, ref_f, err);
        }
    }

    std::sort(all_errors.begin(), all_errors.end());
    printf("  Tol=%.5f  MaxErr=%.5f  MeanErr=%.5f  P95=%.5f  Mismatches=%d/%d\n",
           tol, max_err, (float)(sum_err / total),
           all_errors[(int)(total * 0.95)], err_count, total);
    int pass = (err_count == 0);
    printf("  Result: %s\n\n", pass ? "PASS" : "FAIL");

    delete[] X_int_f; delete[] g_f; delete[] b_f; delete[] Y_gold;
    delete[] X_hw; delete[] g_hw; delete[] b_hw; delete[] Y_hw;
    delete[] X_wide; delete[] Y_wide;
    return pass;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main() {
    printf("\n");
    printf("================================================================\n");
    printf("  DeiT-Tiny LayerNorm Kernel Testbench (INT8)\n");
    printf("  AXI: 128-bit packed (LN_PACK_FACTOR=%d INT8)\n", LN_PACK_FACTOR);
    printf("  Parallel lanes: %d (LN_PE_D)\n", LN_PE_D);
    printf("  Scales from deit_tiny_ranges.json (quantization_params_deit.h)\n");
    printf("  X filled with full INT8 range [-127, 127]\n");
    printf("================================================================\n\n");

    int all_pass = 1;

    // D must be multiple of LN_PACK_FACTOR=16
    // gamma_center: representative DeiT LN gamma (typically 0.8 - 1.8)
    // beta_scale:   DeiT LN beta is near zero; 0.05 is a safe upper bound

    // Test 1: edge case small shape, L0 LN_before scale
    all_pass &= test_layernorm("Small 4x32 [L0 LN_before]",
                               4, 32,
                               DEIT_LAYER0_LN_BEFORE_SCALE_ACT,
                               1.0f, 0.05f);

    // Test 2: production shape, L0 LN_before (scale_out = 10.44/127 ≈ 0.0822)
    all_pass &= test_layernorm("197x192 L0 LN_before",
                               197, 192,
                               DEIT_LAYER0_LN_BEFORE_SCALE_ACT,
                               1.0f, 0.05f);

    // Test 3: L0 LN_after -- larger output scale (14.28/127 ≈ 0.1124)
    //   gamma_center=1.3 reflects L0 LN_after gamma range [~0, 2.629]
    all_pass &= test_layernorm("197x192 L0 LN_after",
                               197, 192,
                               DEIT_LAYER0_LN_AFTER_SCALE_ACT,
                               1.3f, 0.05f);

    // Test 4: L8 LN_after -- worst-case output range (21.54/127 ≈ 0.1696)
    //   gamma_center=1.5 reflects L8 LN_after gamma range [0.671, 2.785]
    all_pass &= test_layernorm("197x192 L8 LN_after (worst-case range)",
                               197, 192,
                               DEIT_LAYER8_LN_AFTER_SCALE_ACT,
                               1.5f, 0.05f);

    // Test 5: max embedding dim, final vit.layernorm scale
    all_pass &= test_layernorm("Max-D 8x256 [final LN]",
                               8, 256,
                               DEIT_LAYERNORM_FINAL_SCALE_ACT,
                               1.0f, 0.05f);

    printf("============================================================\n");
    printf("  OVERALL: %s\n",
           all_pass ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    printf("============================================================\n\n");
    return all_pass ? 0 : 1;
}
