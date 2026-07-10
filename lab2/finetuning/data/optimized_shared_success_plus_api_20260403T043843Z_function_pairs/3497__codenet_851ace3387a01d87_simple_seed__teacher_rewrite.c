/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3497
 * Dataset record id: teacher::codenet_851ace3387a01d87_simple_seed::grounded_direct_v1
 * sample_id: codenet_851ace3387a01d87_simple_seed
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
long long simple_seed(const float *restrict v, int n, float val)
{
    long long r = 0;
    for (int i = 0; i < n; ++i) {
        double x = (double)v[i] / (double)val;
        long long c = (long long)x;
        if (x > (double)c) c += 1;
        long long k = c - 1;
        if (k < 0) k = 0;
        r += k;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_seed(const float *restrict v, int n, float val)
{
    long long r = 0;
    if (n <= 0) return 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    const double dval = (double)val;

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vfloat32m1_t vf = __riscv_vle32_v_f32m1(v + i, vlmax);
        vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(vf, vlmax);
        vfloat64m2_t vx = __riscv_vfdiv_vf_f64m2(vd, dval, vlmax);

        vint64m2_t c = __riscv_vfcvt_rtz_x_f_v_i64m2(vx, vlmax);
        vfloat64m2_t cf = __riscv_vfcvt_f_x_v_f64m2(c, vlmax);
        vbool32_t mask_inc = __riscv_vmflt_vv_f64m2_b32(cf, vx, vlmax);
        c = __riscv_vadd_vx_i64m2_m(mask_inc, c, 1, vlmax);

        vint64m2_t k = __riscv_vsub_vx_i64m2(c, 1, vlmax);
        k = __riscv_vmax_vx_i64m2(k, 0, vlmax);

        vsum = __riscv_vadd_vv_i64m2(vsum, k, vlmax);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    r = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    for (; i < n; ++i) {
        double x = (double)v[i] / dval;
        long long c = (long long)x;
        if (x > (double)c) c += 1;
        long long k = c - 1;
        if (k < 0) k = 0;
        r += k;
    }

    return r;
}
