/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6058
 * Dataset record id: teacher::codenet_48ce117ecfe82d21_simple_seed::whitelist_strict_v1
 * sample_id: codenet_48ce117ecfe82d21_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n)
{
    double b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0;

    for (int i = 0; i < n; ++i) {
        int ai = (int)a[i];
        ai = (ai < 0) ? 0 : ai;
        ai = (ai > 3) ? 3 : ai;

        b0 += (ai == 0) ? 1.0 : 0.0;
        b1 += (ai == 1) ? 1.0 : 0.0;
        b2 += (ai == 2) ? 1.0 : 0.0;
        b3 += (ai == 3) ? 1.0 : 0.0;
    }

    double dp0 = -1.0, dp1 = -1.0, dp2 = -1.0, dp3 = -1.0;
    dp0 = b1;
    dp1 = b2;
    dp2 = b3;
    dp3 = dp0 + dp1 + dp2;

    double ans = (dp0 + 2.0 * dp1 + 3.0 * dp2) / (dp3 + 1.0);
    return ans + 0.0 * b0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n)
{
    int b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    if (n > 0) {
        size_t nsz = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e32m1(nsz);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

        vint32m1_t acc0 = vzero;
        vint32m1_t acc1 = vzero;
        vint32m1_t acc2 = vzero;
        vint32m1_t acc3 = vzero;

        size_t i = 0;
        for (; i + vlmax <= nsz; i += vlmax) {
            vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vlmax);

            vbool32_t mlt1 = __riscv_vmflt_vf_f32m1_b32(va, 1.0f, vlmax);
            vbool32_t mlt2 = __riscv_vmflt_vf_f32m1_b32(va, 2.0f, vlmax);
            vbool32_t mlt3 = __riscv_vmflt_vf_f32m1_b32(va, 3.0f, vlmax);

            vint32m1_t t1 = __riscv_vmerge_vxm_i32m1(vzero, 1, mlt1, vlmax);
            vint32m1_t t2 = __riscv_vmerge_vxm_i32m1(vzero, 1, mlt2, vlmax);
            vint32m1_t t3 = __riscv_vmerge_vxm_i32m1(vzero, 1, mlt3, vlmax);

            vint32m1_t bin0 = t1;
            vint32m1_t bin1 = __riscv_vsub_vv_i32m1(t2, t1, vlmax);
            vint32m1_t bin2 = __riscv_vsub_vv_i32m1(t3, t2, vlmax);
            vint32m1_t bin3 = __riscv_vsub_vv_i32m1(vone, t3, vlmax);

            acc0 = __riscv_vadd_vv_i32m1(acc0, bin0, vlmax);
            acc1 = __riscv_vadd_vv_i32m1(acc1, bin1, vlmax);
            acc2 = __riscv_vadd_vv_i32m1(acc2, bin2, vlmax);
            acc3 = __riscv_vadd_vv_i32m1(acc3, bin3, vlmax);
        }

        vint32m1_t r0 = __riscv_vredsum_vs_i32m1_i32m1(acc0, vzero, vlmax);
        vint32m1_t r1 = __riscv_vredsum_vs_i32m1_i32m1(acc1, vzero, vlmax);
        vint32m1_t r2 = __riscv_vredsum_vs_i32m1_i32m1(acc2, vzero, vlmax);
        vint32m1_t r3 = __riscv_vredsum_vs_i32m1_i32m1(acc3, vzero, vlmax);

        int tmp0[1], tmp1[1], tmp2[1], tmp3[1];
        __riscv_vse32_v_i32m1(tmp0, r0, 1);
        __riscv_vse32_v_i32m1(tmp1, r1, 1);
        __riscv_vse32_v_i32m1(tmp2, r2, 1);
        __riscv_vse32_v_i32m1(tmp3, r3, 1);

        b0 = tmp0[0];
        b1 = tmp1[0];
        b2 = tmp2[0];
        b3 = tmp3[0];

        for (; i < nsz; ++i) {
            float v = a[i];
            if (v < 1.0f) {
                b0 += 1;
            } else if (v < 2.0f) {
                b1 += 1;
            } else if (v < 3.0f) {
                b2 += 1;
            } else {
                b3 += 1;
            }
        }
    }

    double dp0 = (double)b1;
    double dp1 = (double)b2;
    double dp2 = (double)b3;
    double dp3 = dp0 + dp1 + dp2;

    double ans = (dp0 + 2.0 * dp1 + 3.0 * dp2) / (dp3 + 1.0);
    return ans + 0.0 * (double)b0;
}
