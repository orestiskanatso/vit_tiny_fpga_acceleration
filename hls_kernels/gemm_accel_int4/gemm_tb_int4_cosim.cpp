// =============================================================================
// gemm_tb_int4_cosim.cpp -- Minimal co-simulation testbench (INT4)
// =============================================================================
//
// USE THIS FOR: Co-simulation (cosim_design). Do NOT use for csim.
// The full gemm_tb_int4.cpp uses dynamic allocation which causes SIGSEGV.
// This testbench uses only static arrays, sized to the pragma depth= values.
//
// AXI pragma depth values (from gemm_kernel_int4.cpp):
//   A:    depth=6144   (MAX_M*MAX_K/PACK_FACTOR   = 256*768/32)
//   B:    depth=4608   (B_CACHE_WORDS)
//   bias: depth=768    (MAX_N)
//   C:    depth=12288  (MAX_M*MAX_N/PACK_FACTOR_C  = 256*768/16)
//
// Test: 32x32x32 -- single full tile, multiples of both PACK_FACTOR=32 and
//       PACK_FACTOR_C=16. INT4 fill [-7, 7] (avoids DSP slot corner case).
//
// =============================================================================

#include "gemm_kernel_int4.h"
#include "quantization_params_deit.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define TEST_M  32
#define TEST_N  32
#define TEST_K  32

// AXI buffer depths -- must match #pragma HLS INTERFACE depth= in kernel
#define DEPTH_AXI_A    6144
#define DEPTH_AXI_B    4608
#define DEPTH_AXI_BIAS  768
#define DEPTH_AXI_C   12288

// Static arrays (required for cosim -- no dynamic allocation)
static wide_t A_wide [DEPTH_AXI_A];
static wide_t B_wide [DEPTH_AXI_B];
static bias_t bias_hw[DEPTH_AXI_BIAS];
static wide_t C_wide [DEPTH_AXI_C];

// Float golden reference buffers
static float A_f   [TEST_M * TEST_K];
static float B_f   [TEST_K * TEST_N];
static float bias_f[TEST_N];
static float C_gold[TEST_M * TEST_N];

// Scales: DeiT layer 0 Q-projection operating point
static const float SCALE_IN  = DEIT_LAYER0_QKV_SCALE_IN;
static const float SCALE_W   = DEIT_LAYER0_QUERY_SCALE_W;
static const float SCALE_OUT = DEIT_LAYER0_QUERY_SCALE_ACT;

// ---------------------------------------------------------------------------
// Golden reference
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
    printf("  GEMM Co-Sim Testbench (INT4, minimal)\n");
    printf("  Test: %dx%d x %dx%d  bias=1 relu=0\n",
           TEST_M, TEST_K, TEST_K, TEST_N);
    printf("  PACK_FACTOR=%d (A/B)  PACK_FACTOR_C=%d (C)\n",
           PACK_FACTOR, PACK_FACTOR_C);
    printf("  scale_in=%.4f  scale_w=%.4f  scale_out=%.4f\n",
           SCALE_IN, SCALE_W, SCALE_OUT);
    printf("============================================\n\n");

    srand(42);

    // Fill A: INT4 range [-7, 7]
    data_t A_elem[TEST_M * TEST_K];
    for (int i = 0; i < TEST_M * TEST_K; i++) {
        int raw    = (rand() % 15) - 7;   // [-7, 7]
        A_elem[i]  = (data_t)raw;
        A_f[i]     = (float)raw * SCALE_IN;
    }

    // Fill B: INT4 range [-7, 7]
    weight_t B_elem[TEST_K * TEST_N];
    for (int i = 0; i < TEST_K * TEST_N; i++) {
        int raw    = (rand() % 15) - 7;   // [-7, 7]
        B_elem[i]  = (weight_t)raw;
        B_f[i]     = (float)raw * SCALE_W;
    }

    // Fill bias
    for (int i = 0; i < TEST_N; i++) {
        float raw  = ((float)(rand() % 201) - 100) * 0.001f;
        bias_hw[i] = (bias_t)raw;
        bias_f [i] = (float)(bias_t)raw;
    }

    // Pack A (INT4: 4-bit slices, PACK_FACTOR=32 per 128-bit word)
    // TEST_M*TEST_K = 1024 elements -> 32 words
    for (int i = 0; i < TEST_M * TEST_K; i++) {
        int wi = i / PACK_FACTOR;
        int ei = i % PACK_FACTOR;
        A_wide[wi].range(4*(ei+1)-1, 4*ei) = A_elem[i].range(3, 0);
    }

    // Pack B (INT4: same packing)
    // TEST_K*TEST_N = 1024 elements -> 32 words
    for (int i = 0; i < TEST_K * TEST_N; i++) {
        int wi = i / PACK_FACTOR;
        int ei = i % PACK_FACTOR;
        B_wide[wi].range(4*(ei+1)-1, 4*ei) = B_elem[i].range(3, 0);
    }

    // Golden reference
    gemm_golden(A_f, B_f, bias_f, C_gold, TEST_M, TEST_N, TEST_K, 1, 0);

    // *** SINGLE kernel call ***
    gemm_accel_int4(A_wide, B_wide, bias_hw, C_wide,
                    TEST_M, TEST_N, TEST_K,
                    SCALE_IN, SCALE_W, SCALE_OUT,
                    /*use_bias=*/1, /*use_relu=*/0, /*use_gelu=*/0,
                    /*refresh_weights=*/1);

    // Unpack C (INT8: 8-bit slices, PACK_FACTOR_C=16 per 128-bit word)
    float tol     = 2.0f * SCALE_OUT;
    float max_err = 0.0f;
    int   err_count = 0;

    for (int i = 0; i < TEST_M * TEST_N; i++) {
        int wi = i / PACK_FACTOR_C;
        int ei = i % PACK_FACTOR_C;
        ap_uint<8> byte_val = C_wide[wi].range(8*(ei+1)-1, 8*ei);
        ap_int<8>  hw_q     = (ap_int<8>)byte_val;
        float hw_val  = (float)hw_q * SCALE_OUT;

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
