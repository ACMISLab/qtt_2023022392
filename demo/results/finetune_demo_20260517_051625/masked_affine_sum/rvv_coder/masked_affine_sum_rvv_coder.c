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

DEMO_SCALAR_BASELINE float reference_masked_affine_sum(int n, const float *x, const float *scale, const float *bias, float threshold, float *out)
{
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float y = x[i] * scale[i] + bias[i];
        float z = y * y + 0.25f * y - 0.125f;
        if (z > threshold) {
            out[i] = z;
            sum += z;
        } else {
            out[i] = 0.0f;
        }
    }
    return sum;
}

// DEMO_TARGET_BEGIN
float target_masked_affine_sum(int n, const float *x, const float *scale, const float *bias, float threshold, float *out)
{
    if (n <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(scale + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(bias + i, vl);

        vfloat32m1_t vy = __riscv_vfmul_vv_f32m1(vx, vs, vl);
        vy = __riscv_vfadd_vv_f32m1(vy, vb, vl);

        vfloat32m1_t vyy = __riscv_vfmul_vv_f32m1(vy, vy, vl);
        vfloat32m1_t vq = __riscv_vfmul_vf_f32m1(vy, 0.25f, vl);
        vfloat32m1_t vz = __riscv_vfadd_vv_f32m1(vyy, vq, vl);
        vz = __riscv_vfadd_vf_f32m1(vz, -0.125f, vl);

        vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(vz, threshold, vl);
        vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vout = __riscv_vmerge_vvm_f32m1(vout, vz, m, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        vsum = __riscv_vfadd_vv_f32m1(vsum, vout, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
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
    float *x = (float *)malloc((size_t)n * sizeof(float));
    float *scale = (float *)malloc((size_t)n * sizeof(float));
    float *bias = (float *)malloc((size_t)n * sizeof(float));
    float *ref_out = (float *)malloc((size_t)n * sizeof(float));
    float *opt_out = (float *)malloc((size_t)n * sizeof(float));
    if (!x || !scale || !bias || !ref_out || !opt_out) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    uint32_t seed = 67891u;
    for (int i = 0; i < n; i++) {
        x[i] = rand_range(&seed, -12.0f, 12.0f);
        scale[i] = rand_range(&seed, -1.5f, 2.0f);
        bias[i] = rand_range(&seed, -3.0f, 3.0f);
    }

    const float threshold = 12.5f;
    memset(ref_out, 0, (size_t)n * sizeof(float));
    memset(opt_out, 0, (size_t)n * sizeof(float));
    float ref_once = reference_masked_affine_sum(n, x, scale, bias, threshold, ref_out);
    float opt_once = target_masked_affine_sum(n, x, scale, bias, threshold, opt_out);
    float scalar_err = fabsf(ref_once - opt_once);
    float array_err = max_abs_diff(ref_out, opt_out, n);
    float tol = 1.0e-3f * fmaxf(1.0f, fabsf(ref_once));
    int pass = scalar_err <= tol && array_err <= 1.0e-5f;

    float ref_acc = 0.0f;
    double t0 = now_ns();
    for (int r = 0; r < DEMO_REPEAT; r++) {
        ref_acc += reference_masked_affine_sum(n, x, scale, bias, threshold, ref_out);
    }
    double ref_ns = (now_ns() - t0) / (double)DEMO_REPEAT;

    float opt_acc = 0.0f;
    t0 = now_ns();
    for (int r = 0; r < DEMO_REPEAT; r++) {
        opt_acc += target_masked_affine_sum(n, x, scale, bias, threshold, opt_out);
    }
    double opt_ns = (now_ns() - t0) / (double)DEMO_REPEAT;

    g_sink = ref_acc + opt_acc + ref_out[n / 3] + opt_out[n / 5];
    double speedup = opt_ns > 0.0 ? ref_ns / opt_ns : 0.0;
    printf("DEMO_RESULT case=masked_affine_sum status=%s ref_ns=%.3f opt_ns=%.3f speedup=%.6f checksum_ref=%.9g checksum_opt=%.9g max_abs_error=%.9g\n",
           pass ? "pass" : "fail",
           ref_ns,
           opt_ns,
           speedup,
           (double)ref_once,
           (double)opt_once,
           (double)fmaxf(scalar_err, array_err));

    free(x);
    free(scale);
    free(bias);
    free(ref_out);
    free(opt_out);
    return pass ? 0 : 2;
}
