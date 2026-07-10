/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2110
 * Dataset record id: teacher::codenet_4c17b65f51a57890_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c17b65f51a57890_simple_seed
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
double rvv_seed_sum_permutation_pathlen_fp(const float *restrict px,
                                           const float *restrict py,
                                           int n,
                                           int perm_count,
                                           int *restrict cnt_out)
{
    double sqrt(double);

    int cnt = 0;
    double ans = 0.0;

    for (int p = 0; p < perm_count; ++p) {
        cnt++;
        double dis = 0.0;
        int base = p * n;

        for (int i = 0; i < n - 1; ++i) {
            float dx = px[base + i] - px[base + i + 1];
            float dy = py[base + i] - py[base + i + 1];
            dis += sqrt((double)dx * (double)dx + (double)dy * (double)dy);
        }

        ans += dis;
    }

    if (cnt_out) {
        *cnt_out = cnt;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_sum_permutation_pathlen_fp(const float *restrict px, const float *restrict py, int n, int perm_count, int *restrict cnt_out)
{
    int cnt = 0;
    double ans = 0.0;

    for (int p = 0; p < perm_count; ++p) {
        cnt++;
        int base = p * n;

        int m = n - 1;
        if (m > 0) {
            const float *restrict x = px + base;
            const float *restrict y = py + base;

            size_t vlmax = __riscv_vsetvl_e64m2((size_t)m);
            vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

            int i = 0;
            while (i < m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

                vfloat32m1_t vx0 = __riscv_vle32_v_f32m1(x + i, vl);
                vfloat32m1_t vx1 = __riscv_vle32_v_f32m1(x + i + 1, vl);
                vfloat32m1_t vy0 = __riscv_vle32_v_f32m1(y + i, vl);
                vfloat32m1_t vy1 = __riscv_vle32_v_f32m1(y + i + 1, vl);

                vfloat32m1_t vdx = __riscv_vfsub_vv_f32m1(vx0, vx1, vl);
                vfloat32m1_t vdy = __riscv_vfsub_vv_f32m1(vy0, vy1, vl);

                __riscv_vsetvl_e64m2(vl);
                vfloat64m2_t vdx64 = __riscv_vfwcvt_f_f_v_f64m2(vdx, vl);
                vfloat64m2_t vdy64 = __riscv_vfwcvt_f_f_v_f64m2(vdy, vl);

                vfloat64m2_t vdx2 = __riscv_vfmul_vv_f64m2(vdx64, vdx64, vl);
                vfloat64m2_t vdy2 = __riscv_vfmul_vv_f64m2(vdy64, vdy64, vl);
                vfloat64m2_t vdist2 = __riscv_vfadd_vv_f64m2(vdx2, vdy2, vl);
                vfloat64m2_t vlen = __riscv_vfsqrt_v_f64m2(vdist2, vl);
                vsum = __riscv_vfadd_vv_f64m2(vsum, vlen, vl);

                i += (int)vl;
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
            ans += __riscv_vfmv_f_s_f64m1_f64(vred);
        }
    }

    if (cnt_out) {
        *cnt_out = cnt;
    }
    return ans;
}
