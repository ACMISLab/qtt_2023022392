/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2772
 * Dataset record id: teacher::codenet_6641560925f2bd2d_simple_seed::grounded_direct_v1
 * sample_id: codenet_6641560925f2bd2d_simple_seed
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
void codenet_simple_seed_fp_v1(double *restrict dp, const double *restrict p, int n) {
    const int stride = n + 2;
    for (int curr = 1; curr < n; ++curr) {
        const double pc = p[curr];
        const double qc = 1.0 - pc;
        const double *restrict prev = dp + (curr - 1) * stride;
        double *restrict row = dp + curr * stride;

        for (int i = 0; i <= curr + 1; ++i) {
            double v = prev[i] * qc;
            if (i > 0) v += prev[i - 1] * pc;
            row[i] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(double *restrict dp, const double *restrict p, int n)
{
    const int stride = n + 2;

    for (int curr = 1; curr < n; ++curr) {
        const double pc = p[curr];
        const double qc = 1.0 - pc;

        const double *restrict prev = dp + (curr - 1) * stride;
        double *restrict row = dp + curr * stride;

        row[0] = prev[0] * qc;

        const size_t len = (size_t)curr + 2; /* i in [0, curr+1] */
        size_t i = 1;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e64m1(len - i);
            vfloat64m1_t v_prev_i = __riscv_vle64_v_f64m1(prev + i, vl);
            vfloat64m1_t v_prev_im1 = __riscv_vle64_v_f64m1(prev + (i - 1), vl);

            v_prev_i = __riscv_vfmul_vf_f64m1(v_prev_i, qc, vl);
            v_prev_im1 = __riscv_vfmul_vf_f64m1(v_prev_im1, pc, vl);
            vfloat64m1_t v_out = __riscv_vfadd_vv_f64m1(v_prev_i, v_prev_im1, vl);

            __riscv_vse64_v_f64m1(row + i, v_out, vl);
            i += vl;
        }
    }
}
