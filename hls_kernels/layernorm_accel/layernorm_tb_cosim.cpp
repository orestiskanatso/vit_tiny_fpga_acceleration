// =============================================================================
// layernorm_tb_cosim.cpp -- Minimal co-simulation testbench for LayerNorm (INT8)
// =============================================================================
//
// USE THIS FOR: Co-simulation (cosim_design). Do NOT use for csim.
//
// INT8 changes:
//   - X and Y are now ln_wide_t* (packed, 16 INT8 per 128-bit word).
//   - layernorm_accel call includes scale_out.
//   - Static arrays sized to pragma depth values (4096 words).
//   - One kernel call, static arrays (cosim SIGSEGV mitigation).
//
// Test shape: M=4, D=32 (32/16=2 words per row, 4*2=8 words total).
// Correctness check: dequantize Y with scale_out, verify mean≈0, stddev≈1.
//
// =============================================================================

#include "layernorm_kernel.h"
#include <cstdio>
#include <cmath>

#define CS_M   4
#define CS_D   32   // multiple of LN_PACK_FACTOR=16

#define DEPTH_X_Y  4096   // must match depth= in INTERFACE pragmas
#define DEPTH_AB    256   // must match depth= for gamma/beta

static ln_wide_t   X_wide [DEPTH_X_Y];
static ln_wide_t   Y_wide [DEPTH_X_Y];
static ln_affine_t gamma  [DEPTH_AB];
static ln_affine_t beta   [DEPTH_AB];

static const float SCALE_OUT = 1.0f / 127.0f;

int main() {
    const float eps = 1e-5f;

    // Fill X with int8 values in [-40, 40] (deterministic LCG pattern)
    ln_data_t X_elem[CS_M * CS_D];
    for (int i = 0; i < CS_M * CS_D; i++) {
        int lcg = (int)(((unsigned)(i * 1103515245u + 12345u) >> 16) & 0x7fff);
        int raw = (lcg % 81) - 40;   // [-40, 40]
        X_elem[i] = (ln_data_t)raw;
    }

    // Pack X into wide array (8-bit slices)
    for (int i = 0; i < CS_M * CS_D; i++) {
        int wi = i / LN_PACK_FACTOR;
        int ei = i % LN_PACK_FACTOR;
        X_wide[wi].range(8*(ei+1)-1, 8*ei) = X_elem[i].range(7, 0);
    }

    // gamma=1/10 (pre-scaled so Y_float ≈ normalized * 0.1 -> maps to int8),
    // beta=0 (zero shift)
    for (int d = 0; d < CS_D; d++) {
        gamma[d] = (ln_affine_t)(1.0f / 10.0f);
        beta [d] = (ln_affine_t)0.0f;
    }

    // Single kernel call
    layernorm_accel(X_wide, gamma, beta, Y_wide, CS_M, CS_D, eps, SCALE_OUT);

    // Unpack Y and dequantize
    ln_data_t Y_elem[CS_M * CS_D];
    for (int i = 0; i < CS_M * CS_D; i++) {
        int wi = i / LN_PACK_FACTOR;
        int ei = i % LN_PACK_FACTOR;
        Y_elem[i].range(7, 0) = Y_wide[wi].range(8*(ei+1)-1, 8*ei);
    }

    // Correctness check: with gamma=1/10, beta=0, and scale_out=1/127:
    // Y_float = normalized_int * (1/10) and is requantized at 1/127 steps.
    // Mean of Y_float should be ~0, stddev should be ~(1/10).
    int pass = 1;
    for (int i = 0; i < CS_M; i++) {
        double sum = 0.0, ssq = 0.0;
        for (int d = 0; d < CS_D; d++) {
            double v = (double)Y_elem[i * CS_D + d] * SCALE_OUT;
            sum += v;
            ssq += v * v;
        }
        double mean = sum / CS_D;
        double var  = ssq / CS_D - mean * mean;
        // Normalized output * gamma(1/10): stddev ≈ 0.1 -> var ≈ 0.01
        // Allow generous range: mean in [-0.02, 0.02], var in [0.005, 0.02]
        if (fabs(mean) > 0.02 || var < 0.005 || var > 0.02) {
            printf("COSIM CHECK FAIL row %d: mean=%.5f var=%.5f\n",
                   i, mean, var);
            pass = 0;
        }
    }
    printf("LayerNorm co-sim INT8: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
