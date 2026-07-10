/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0804
 * Dataset record id: teacher::codenet_114a818f4d221da9_simple_seed::grounded_direct_v1
 * sample_id: codenet_114a818f4d221da9_simple_seed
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
double max_vec2_norm(const float *restrict f, const float *restrict s, int n)
{
    double sqrt(double);

    double ret = 0.0;
    for (int i = 0; i < n; ++i) {
        double xf = (double)f[i];
        double xs = (double)s[i];
        double v = sqrt(xf * xf + xs * xs);
        ret = (v > ret) ? v : ret;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_vec2_norm(const float *restrict f, const float *restrict s, int n)
{
    double sqrt(double);

    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    int vec_cnt = (n / (int)vlmax) * (int)vlmax;

    vfloat64m2_t vmax = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < vec_cnt; i += (int)vlmax) {
        vfloat32m1_t vf = __riscv_vle32_v_f32m1(f + i, vlmax);
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(s + i, vlmax);

        vfloat64m2_t vfd = __riscv_vfwcvt_f_f_v_f64m2(vf, vlmax);
        vfloat64m2_t vsd = __riscv_vfwcvt_f_f_v_f64m2(vs, vlmax);

        vfloat64m2_t vff = __riscv_vfmul_vv_f64m2(vfd, vfd, vlmax);
        vfloat64m2_t vss = __riscv_vfmul_vv_f64m2(vsd, vsd, vlmax);
        vfloat64m2_t vnorm2 = __riscv_vfadd_vv_f64m2(vff, vss, vlmax);

        vbool32_t take = __riscv_vmfgt_vv_f64m2_b32(vnorm2, vmax, vlmax);
        vmax = __riscv_vmerge_vvm_f64m2(vmax, vnorm2, take, vlmax);
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m2_f64m1(vmax, vinit, vlmax);
    double max_sq = __riscv_vfmv_f_s_f64m1_f64(vred);

    for (int i = vec_cnt; i < n; ++i) {
        double xf = (double)f[i];
        double xs = (double)s[i];
        double v = xf * xf + xs * xs;
        if (v > max_sq) {
            max_sq = v;
        }
    }

    return sqrt(max_sq);
}
