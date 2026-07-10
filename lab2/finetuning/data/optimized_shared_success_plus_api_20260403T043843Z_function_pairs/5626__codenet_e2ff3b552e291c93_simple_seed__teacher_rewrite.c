/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5626
 * Dataset record id: teacher::codenet_e2ff3b552e291c93_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2ff3b552e291c93_simple_seed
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
double codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n)
{
    long long kensa = 1;
    for (int i = 0; i < 20; ++i) {
        kensa *= 2;
    }

    double goukei = 0.0;
    const double scale = (double)kensa;

    for (int i = 0; i < n; ++i) {
        const double v = (double)in[i] * scale;
        out[i] = (float)v;
        goukei += v;
    }

    return goukei;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    const double scale = (double)(1ULL << 20);
    const float scale_f = (float)scale;

    size_t vlmax = __riscv_vsetvl_e64m8((size_t)n);
    vfloat64m8_t vacc = __riscv_vfmv_v_f_f64m8(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
        vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vx, scale_f, vl);
        __riscv_vse32_v_f32m4(out + i, vout, vl);

        vfloat64m8_t v64 = __riscv_vfwcvt_f_f_v_f64m8(vout, vl);
        vacc = __riscv_vfadd_vv_f64m8(vacc, v64, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m8_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
