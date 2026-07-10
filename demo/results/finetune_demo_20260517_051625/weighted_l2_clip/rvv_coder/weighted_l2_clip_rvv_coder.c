#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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

DEMO_SCALAR_BASELINE float reference_weighted_l2_clip(int n, const float *a, const float *b, const float *w, float lower, float upper)
{
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        float diff = a[i] - b[i];
        float term = diff * diff * w[i];
        if (term < lower) {
            term = lower;
        } else if (term > upper) {
            term = upper;
        }
        acc += term;
    }
    return acc;
}

// DEMO_TARGET_BEGIN
float target_weighted_l2_clip(int n, const float *a, const float *b, const float *w, float lower, float upper)
{
    if (n <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
        vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + i, vl);

        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(va, vb, vl);
        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
        vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vsq, vw, vl);

        vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vterm, lower, vl);
        vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(vterm, upper, vl);
        vterm = __riscv_vfmerge_vfm_f32m1(vterm, lower, m_lt, vl);
        vterm = __riscv_vfmerge_vfm_f32m1(vterm, upper, m_gt, vl);

        vacc = __riscv_vfadd_vv_f32m1(vacc, vterm, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}
// DEMO_TARGET_END

int main(void)
{
    int n = DEMO_N;
    float *a = (float *)malloc((size_t)n * sizeof(float));
    float *b = (float *)malloc((size_t)n * sizeof(float));
    float *w = (float *)malloc((size_t)n * sizeof(float));
    if (!a || !b || !w) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    uint32_t seed = 12345u;
    for (int i = 0; i < n; i++) {
        a[i] = rand_range(&seed, -8.0f, 8.0f);
        b[i] = rand_range(&seed, -8.0f, 8.0f);
        w[i] = rand_range(&seed, 0.10f, 2.25f);
    }

    const float lower = 0.015f;
    const float upper = 37.0f;
    float ref_once = reference_weighted_l2_clip(n, a, b, w, lower, upper);
    float opt_once = target_weighted_l2_clip(n, a, b, w, lower, upper);
    float abs_err = fabsf(ref_once - opt_once);
    float tol = 1.0e-3f * fmaxf(1.0f, fabsf(ref_once));
    int pass = abs_err <= tol;

    float ref_acc = 0.0f;
    double t0 = now_ns();
    for (int r = 0; r < DEMO_REPEAT; r++) {
        ref_acc += reference_weighted_l2_clip(n - (r & 1), a, b, w, lower, upper);
    }
    double ref_ns = (now_ns() - t0) / (double)DEMO_REPEAT;

    float opt_acc = 0.0f;
    t0 = now_ns();
    for (int r = 0; r < DEMO_REPEAT; r++) {
        opt_acc += target_weighted_l2_clip(n - (r & 1), a, b, w, lower, upper);
    }
    double opt_ns = (now_ns() - t0) / (double)DEMO_REPEAT;

    g_sink = ref_acc + opt_acc;
    double speedup = opt_ns > 0.0 ? ref_ns / opt_ns : 0.0;
    printf("DEMO_RESULT case=weighted_l2_clip status=%s ref_ns=%.3f opt_ns=%.3f speedup=%.6f checksum_ref=%.9g checksum_opt=%.9g max_abs_error=%.9g\n",
           pass ? "pass" : "fail",
           ref_ns,
           opt_ns,
           speedup,
           (double)ref_once,
           (double)opt_once,
           (double)abs_err);

    free(a);
    free(b);
    free(w);
    return pass ? 0 : 2;
}
