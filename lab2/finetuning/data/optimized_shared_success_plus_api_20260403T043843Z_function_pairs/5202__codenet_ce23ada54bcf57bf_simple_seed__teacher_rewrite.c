/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5202
 * Dataset record id: teacher::codenet_ce23ada54bcf57bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce23ada54bcf57bf_simple_seed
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
double rvv_seed_max_or_max_abs_diff_f32(const float *restrict v, int n, int p) {
    double d = 0.0;
    if (p == -1) {
        for (int i = 0; i < n; ++i) {
            double x = (double)v[i];
            d = (d > x) ? d : x;
        }
    } else {
        double pivot = (double)v[p];
        for (int i = 0; i < n; ++i) {
            double diff = (double)v[i] - pivot;
            diff = (diff < 0.0) ? -diff : diff;
            d = (d > diff) ? d : diff;
        }
    }
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_max_or_max_abs_diff_f32(const float *restrict v, int n, int p)
{
    if (n <= 0) return 0.0;

    double d = 0.0;
    size_t vl = __riscv_vsetvl_e32m2((size_t)n);
    int n_vec = n - (n % (int)vl);
    vfloat64m4_t vmaxv = __riscv_vfmv_v_f_f64m4(0.0, vl);

    if (p == -1) {
        int i = 0;
        for (; i < n_vec; i += (int)vl) {
            vfloat32m2_t vx = __riscv_vle32_v_f32m2(v + i, vl);
            vfloat64m4_t vx64 = __riscv_vfwcvt_f_f_v_f64m4(vx, vl);
            vmaxv = __riscv_vfmax_vv_f64m4(vmaxv, vx64, vl);
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vrs = __riscv_vfredmax_vs_f64m4_f64m1(vmaxv, vinit, vl);
        d = __riscv_vfmv_f_s_f64m1_f64(vrs);
        for (; i < n; ++i) {
            double x = (double)v[i];
            d = (d > x) ? d : x;
        }
    } else {
        double pivot = (double)v[p];
        int i = 0;
        for (; i < n_vec; i += (int)vl) {
            vfloat32m2_t vx = __riscv_vle32_v_f32m2(v + i, vl);
            vfloat64m4_t vx64 = __riscv_vfwcvt_f_f_v_f64m4(vx, vl);
            vfloat64m4_t vdiff = __riscv_vfsub_vf_f64m4(vx64, pivot, vl);
            vdiff = __riscv_vfabs_v_f64m4(vdiff, vl);
            vmaxv = __riscv_vfmax_vv_f64m4(vmaxv, vdiff, vl);
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vrs = __riscv_vfredmax_vs_f64m4_f64m1(vmaxv, vinit, vl);
        d = __riscv_vfmv_f_s_f64m1_f64(vrs);
        for (; i < n; ++i) {
            double diff = (double)v[i] - pivot;
            diff = (diff < 0.0) ? -diff : diff;
            d = (d > diff) ? d : diff;
        }
    }

    return d;
}
