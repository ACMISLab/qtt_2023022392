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

    int i = 1;
    int interior = n - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while (i < n - 1) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - 1 - i));

        vfloat32m1_t v0 = __riscv_vle32_v_f32m1(in + i - 1, vl);
        vfloat32m1_t v1 = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t v2 = __riscv_vle32_v_f32m1(in + i + 1, vl);

        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(v0, 0.25f, vl);
        vout = __riscv_vfmacc_vf_f32m1(vout, 0.5f, v1, vl);
        vout = __riscv_vfmacc_vf_f32m1(vout, -0.125f, v2, vl);

        __riscv_vse32_v_f32m1(out + i, vout, vl);

        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vout, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vabs, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    energy += __riscv_vfmv_f_s_f32m1_f32(vred);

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
