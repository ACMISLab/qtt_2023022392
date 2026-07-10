/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6819
 * Dataset record id: teacher::codenet_5a982a52e8d0751f_simple_seed::grounded_direct_v1
 * sample_id: codenet_5a982a52e8d0751f_simple_seed
 * split: val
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
void rvv_simple_seed_fp_v1(const float *restrict p, int n, double *restrict dp) {
    if (n <= 0) return;

    const int stride = n + 2;

    const double p0 = (double)p[0];
    double *restrict row0 = dp;
    row0[0] = 1.0 - p0;
    row0[1] = p0;
    row0[2] = 0.0;

    for (int curr = 1; curr < n; ++curr) {
        const double pc = (double)p[curr];
        const double inv = 1.0 - pc;

        const double *restrict prev = dp + (curr - 1) * stride;
        double *restrict cur = dp + curr * stride;

        cur[0] = prev[0] * inv;
        for (int i = 1; i <= curr + 1; ++i) {
            cur[i] = prev[i - 1] * pc + prev[i] * inv;
        }
        cur[curr + 2] = 0.0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_simple_seed_fp_v1(const float *restrict p, int n, double *restrict dp)
{
    if (n <= 0) return;

    const int stride = n + 2;

    const double p0 = (double)p[0];
    double *restrict row0 = dp;
    row0[0] = 1.0 - p0;
    row0[1] = p0;
    row0[2] = 0.0;

    for (int curr = 1; curr < n; ++curr) {
        const double pc = (double)p[curr];
        const double inv = 1.0 - pc;

        const double *restrict prev = dp + (curr - 1) * stride;
        double *restrict cur = dp + curr * stride;

        cur[0] = prev[0] * inv;

        int len = curr + 1; /* i = 1..curr+1 */
        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
            vfloat64m1_t v_prev_im1 = __riscv_vle64_v_f64m1(prev + off, vl);
            vfloat64m1_t v_prev_i   = __riscv_vle64_v_f64m1(prev + off + 1, vl);
            vfloat64m1_t s = __riscv_vfmul_vf_f64m1(v_prev_im1, pc, vl);
            s = __riscv_vfmacc_vf_f64m1(s, inv, v_prev_i, vl);
            __riscv_vse64_v_f64m1(cur + off + 1, s, vl);
            off += (int)vl;
        }

        cur[curr + 2] = 0.0;
    }
}
