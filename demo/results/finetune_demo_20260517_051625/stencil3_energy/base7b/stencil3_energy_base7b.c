#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>

#ifndef DEMO_N
#define DEMO_N 8192
#endif

#ifndef DEMO_REPEAT
#define DEMO_REPEAT 512
#endif

static volatile float g_sink;

#if defined(__GNUC__)
#define DEMO_SCALAR_BASELINE __attribute__((noinline,optimize("no-tree-vectorize")))
#else
#define DEMO_SCALAR_BASELINE
#endif

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000000000.0 + (double)ts.tv_nsec;
}

static uint32_t lcg_next(uint32_t *state)
{
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

static float rand_range(uint32_t *state, float lo, float hi)
{
    float unit = (float)((lcg_next(state) >> 8) & 0x00ffffffu) / 16777215.0f;
    return lo + (hi - lo) * unit;
}

DEMO_SCALAR_BASELINE float reference_stencil3_energy(int n, const float *in, float *out)
{
    if (n <= 0) {
        return 0.0f;
    }
    if (n == 1) {
        out[0] = in[0];
        return fabsf(out[0]);
    }

    out[0] = in[0];
    out[n - 1] = in[n - 1];
    float energy = fabsf(out[0]) + fabsf(out[n - 1]);
    for (int i = 1; i < n - 1; i++) {
        float y = 0.25f * in[i - 1] + 0.5f * in[i] - 0.125f * in[i + 1];
        out[i] = y;
        energy += fabsf(y);
    }
    return energy;
}

// DEMO_TARGET_BEGIN
float target_stencil3_energy(int n, const float *in, float *out)
{
    if (n <= 0) {
        return 0.0f;
    }
    if (n == 1) {
        out[0] = in[0];
        return fabsf(out[0]);
    }

    out[0] = in[0];
    out[n - 1] = in[n - 1];
    float energy = fabsf(out[0]) + fabsf(out[n - 1]);

    size_t vlmax = __riscv_vsetvl_e32m128(n - 2);
    vfloat32m128_t vin0 = __riscv_vle32_v_f32m128(in + 1, vlmax);
    vfloat32m128_t vin1 = __riscv_vle32_v_f32m128(in + 2, vlmax);
    vfloat32m128_t vout = __riscv_vmacc_vv_f32m128(vin0, vin1, __riscv_vsll_vx_f32m128(vin0, 2), vlmax);
    vout = __riscv_vsub_vv_f32m128(vout, __riscv_vsrl_vx_f32m128(vin1, 2), vlmax);
    vout = __riscv_vfmul_vf_f32m128(vout, 0.25f, vlmax);
    vout = __riscv_vadd_vv_f32m128(vout, __riscv_vsll_vx_f32m128(vin0, 1), vlmax);
    vout = __riscv_vfmul_vf_f32m128(vout, 0.5f, vlmax);

    for (size_t i = vlmax; i < n - 2; i++) {
        float y = 0.25f * in[i - 1] + 0.5f * in[i] - 0.125f * in[i + 1];
        out[i] = y;
        energy += fabsf(y);
    }

    return energy;
}
// DEMO_TARGET_END

static float max_abs_diff(const float *a, const float *b, int n)
{
    float err = 0.0f;
    for (int i = 0; i < n; i++) {
        err = fmaxf(err, fabsf(a[i] - b[i]));
    }
    return err;
}

int main(void)
{
    int n = DEMO_N;
    float *in = (float *)malloc((size_t)n * sizeof(float));
    float *ref_out = (float *)malloc((size_t)n * sizeof(float));
    float *opt_out = (float *)malloc((size_t)n * sizeof(float));
    if (!in || !ref_out || !opt_out) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    uint32_t seed = 424242u;
    for (int i = 0; i < n; i++) {
        in[i] = rand_range(&seed, -20.0f, 20.0f);
    }

    memset(ref_out, 0, (size_t)n * sizeof(float));
    memset(opt_out, 0, (size_t)n * sizeof(float));
    float ref_once = reference_stencil3_energy(n, in, ref_out);
    float opt_once = target_stencil3_energy(n, in, opt_out);
    float scalar_err = fabsf(ref_once - opt_once);
    float array_err = max_abs_diff(ref_out, opt_out, n);
    float tol = 1.0e-3f * fmaxf(1.0f, fabsf(ref_once));
    int pass = scalar_err <= tol && array_err <= 1.0e-5f;

    float ref_acc = 0.0f;
    double t0 = now_ns();
    for (int r = 0; r < DEMO_REPEAT; r++) {
        ref_acc += reference_stencil3_energy(n, in, ref_out);
    }
    double ref_ns = (now_ns() - t0) / (double)DEMO_REPEAT;

    float opt_acc = 0.0f;
    t0 = now_ns();
    for (int r = 0; r < DEMO_REPEAT; r++) {
        opt_acc += target_stencil3_energy(n, in, opt_out);
    }
    double opt_ns = (now_ns() - t0) / (double)DEMO_REPEAT;

    g_sink = ref_acc + opt_acc + ref_out[n / 4] + opt_out[n / 6];
    double speedup = opt_ns > 0.0 ? ref_ns / opt_ns : 0.0;
    printf("DEMO_RESULT case=stencil3_energy status=%s ref_ns=%.3f opt_ns=%.3f speedup=%.6f checksum_ref=%.9g checksum_opt=%.9g max_abs_error=%.9g\n",
           pass ? "pass" : "fail",
           ref_ns,
           opt_ns,
           speedup,
           (double)ref_once,
           (double)opt_once,
           (double)fmaxf(scalar_err, array_err));

    free(in);
    free(ref_out);
    free(opt_out);
    return pass ? 0 : 2;
}
