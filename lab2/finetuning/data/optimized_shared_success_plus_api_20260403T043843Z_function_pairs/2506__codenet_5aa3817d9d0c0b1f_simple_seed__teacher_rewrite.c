/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2506
 * Dataset record id: teacher::codenet_5aa3817d9d0c0b1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_5aa3817d9d0c0b1f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double kitaichi_seed_fp(long long N, double *restrict ts) {
    double d = 0.0;
    if (N <= 0) return 0.0;

    for (long long i = 1; i <= N; ++i) {
        double t = (double)i / (double)N;
        ts[i - 1] = t;
        d += t;
    }
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double kitaichi_seed_fp(long long N, double *restrict ts)
{
    if (N <= 0) {
        return 0.0;
    }

    const double Nd = (double)N;
    size_t vl = __riscv_vsetvl_e64m1((size_t)N);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    long long i = 0;
    long long limit = N - (long long)vl;
    while (i <= limit) {
        vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, (unsigned long long)(i + 1), vl);
        vfloat64m1_t vf = __riscv_vfcvt_f_xu_v_f64m1(idx, vl);
        vfloat64m1_t vt = __riscv_vfdiv_vf_f64m1(vf, Nd, vl);
        __riscv_vse64_v_f64m1(ts + i, vt, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vt, vl);
        i += (long long)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vl);
    double d = __riscv_vfmv_f_s_f64m1_f64(red);

    for (; i < N; ++i) {
        double t = (double)(i + 1) / Nd;
        ts[i] = t;
        d += t;
    }

    return d;
}
