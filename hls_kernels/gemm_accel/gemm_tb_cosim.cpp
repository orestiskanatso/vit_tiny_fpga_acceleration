// =============================================================================
// gemm_tb_cosim.cpp -- Minimal co-simulation testbench (INT8)
// =============================================================================
//
// USE THIS FOR: Co-simulation (cosim_design). Do NOT use for csim.
// The full gemm_tb.cpp uses dynamic allocation which causes SIGSEGV in cosim.
// This testbench uses only static arrays.
//
// INT8 changes:
//   - data_t = ap_int<8>, weight_t = ap_int<8>; PACK_FACTOR=16.
//   - bias stays as bias_t (ap_fixed<16,6>), narrow (not packed).
//   - Test shape: 32x32x32 -- multiples of PACK_FACTOR=16.
//   - Pack/unpack uses 8-bit slices.
//   - gemm_accel call includes scale_in, scale_w, scale_out.
//
// Scales: DeiT layer 0 Q-projection (from quantization_params_deit.h).
//   scale_in  = L0 LN_before output  (10.444/127)
//   scale_w   = L0 query weight      (0.476/127)
//   scale_out = L0 query activation  (5.551/127)
//
// Comparison: golden is clamped to INT8 range [-128,127]*scale_out before
// computing error, matching HW saturation. With full ±127 A/B and K=32,
// max C_gold ≈ ±159 (float), which saturates in HW -- clamping is required.
//
// Co-sim buffer depths match the pragma depth= values in gemm_kernel.cpp:
//   A, B, C: 10240 words x 16 bytes = 163840 bytes
//   bias:      768 elements x 2 bytes =   1536 bytes
//
// =============================================================================

#include "gemm_kernel.h"
#include "quantization_params_deit.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define TEST_M  32
#define TEST_N  32
#define TEST_K  32

// Depths in WORDS for wide arrays (must match pragma depth=)
#define DEPTH_AXI_A    10240
#define DEPTH_AXI_B    10240
#define DEPTH_AXI_C    10240
#define DEPTH_BIAS       768

// Static arrays (required for cosim -- no dynamic allocation)
static wide_t A_wide [DEPTH_AXI_A];
static wide_t B_wide [DEPTH_AXI_B];
static bias_t bias_hw[DEPTH_BIAS];
static wide_t C_wide [DEPTH_AXI_C];

static float A_f   [TEST_M * TEST_K];
static float B_f   [TEST_K * TEST_N];
static float bias_f[TEST_N];
static float C_gold[TEST_M * TEST_N];

// Scales: DeiT layer 0 Q-projection operating point
static const float SCALE_IN  = DEIT_LAYER0_QKV_SCALE_IN;
static const float SCALE_W   = DEIT_LAYER0_QUERY_SCALE_W;
static const float SCALE_OUT = DEIT_LAYER0_QUERY_SCALE_ACT;

// ---------------------------------------------------------------------------
// Golden reference (float, uses piecewise-linear GELU to match kernel exactly)
// ---------------------------------------------------------------------------
static void gemm_golden(
    const float *A, const float *B, const float *bias, float *C,
    int M, int N, int K, int use_bias, int use_relu
) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += A[i*K+k] * B[k*N+j];
            if (use_bias) sum += bias[j];
            if (use_relu && sum < 0.0f) sum = 0.0f;
            C[i*N+j] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Main -- ONE kernel call, static arrays
// ---------------------------------------------------------------------------
int main() {
    printf("\n============================================\n");
    printf("  GEMM Co-Sim Testbench (INT8, minimal)\n");
    printf("  Test: %dx%d x %dx%d  bias=1 relu=0 gelu=0\n",
           TEST_M, TEST_K, TEST_K, TEST_N);
    printf("  PACK_FACTOR=%d  scale_in=%.4f  scale_w=%.4f  scale_out=%.4f\n",
           PACK_FACTOR, SCALE_IN, SCALE_W, SCALE_OUT);
    printf("============================================\n\n");

    srand(42);

    // Fill A: full INT8 range [-127, 127] -- matches real quantized activation range
    data_t A_elem[TEST_M * TEST_K];
    for (int i = 0; i < TEST_M * TEST_K; i++) {
        int raw  = (rand() % 255) - 127;
        A_elem[i] = (data_t)raw;
        A_f[i]    = (float)raw * SCALE_IN;
    }

    // Fill B: full INT8 range [-127, 127] -- matches real quantized weight range
    weight_t B_elem[TEST_K * TEST_N];
    for (int i = 0; i < TEST_K * TEST_N; i++) {
        int raw  = (rand() % 255) - 127;
        B_elem[i] = (weight_t)raw;
        B_f[i]    = (float)raw * SCALE_W;
    }

    for (int i = 0; i < TEST_N; i++) {
        float raw = ((float)(rand() % 201) - 100) * 0.001f;
        bias_hw[i] = (bias_t)raw;
        bias_f [i] = (float)(bias_t)raw;
    }

    // Pack A into wide static array (TEST_M*TEST_K=1024 elements -> 64 words)
    for (int i = 0; i < TEST_M * TEST_K; i++) {
        int wi = i / PACK_FACTOR, ei = i % PACK_FACTOR;
        A_wide[wi].range(8*(ei+1)-1, 8*ei) = A_elem[i].range(7, 0);
    }
    // Pack B into wide static array (TEST_K*TEST_N=1024 elements -> 64 words)
    for (int i = 0; i < TEST_K * TEST_N; i++) {
        int wi = i / PACK_FACTOR, ei = i % PACK_FACTOR;
        B_wide[wi].range(8*(ei+1)-1, 8*ei) = B_elem[i].range(7, 0);
    }

    // Golden reference
    gemm_golden(A_f, B_f, bias_f, C_gold, TEST_M, TEST_N, TEST_K, 1, 0);

    // *** SINGLE kernel call ***
    gemm_accel(A_wide, B_wide, bias_hw, C_wide,
               TEST_M, TEST_N, TEST_K,
               SCALE_IN, SCALE_W, SCALE_OUT,
               /*use_bias=*/1, /*use_relu=*/0, /*use_gelu=*/0,
               /*refresh_weights=*/1);

    // Unpack and compare
    float tol     = 2.0f * SCALE_OUT;
    float max_err = 0.0f;
    int   err_count = 0;

    for (int i = 0; i < TEST_M * TEST_N; i++) {
        int wi = i / PACK_FACTOR, ei = i % PACK_FACTOR;
        data_t hw_q;
        hw_q.range(7, 0) = C_wide[wi].range(8*(ei+1)-1, 8*ei);
        float hw_val  = (float)hw_q * SCALE_OUT;
        // Clamp golden to INT8 representable range, mirroring HW saturation
        float ref_q = roundf(C_gold[i] / SCALE_OUT);
        if (ref_q >  127.0f) ref_q =  127.0f;
        if (ref_q < -128.0f) ref_q = -128.0f;
        float ref_val = ref_q * SCALE_OUT;
        float err = fabsf(hw_val - ref_val);
        if (err > max_err) max_err = err;
        if (err > tol) {
            err_count++;
            if (err_count <= 5)
                printf("  MISMATCH [%d]: HW=%.4f REF=%.4f err=%.4f\n",
                       i, hw_val, ref_val, err);
        }
    }

    printf("  Tolerance: %.4f  Max error: %.6f\n", tol, max_err);
    printf("  Mismatches: %d / %d\n", err_count, TEST_M * TEST_N);

    int pass = (err_count == 0);
    printf("\n  COSIM: %s\n\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
