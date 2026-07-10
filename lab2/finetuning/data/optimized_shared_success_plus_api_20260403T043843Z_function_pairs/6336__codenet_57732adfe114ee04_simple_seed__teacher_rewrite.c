/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6336
 * Dataset record id: teacher::codenet_57732adfe114ee04_simple_seed::skeleton_first_v1
 * sample_id: codenet_57732adfe114ee04_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int count_majority_matches(const int *sen, const int *f, int R, int C) {
    int res = 0;
    for (int j = 0; j < C; ++j) {
        int cc = 0;
        for (int i = 0; i < R; ++i) {
            int s = sen[i * C + j];
            if ((!s && !f[i]) || (s && f[i])) {
                cc++;
            }
        }
        if (cc > R - cc) {
            res += cc;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_majority_matches(const int *sen, const int *f, int R, int C)
{
    if (R <= 0 || C <= 0) return 0;

    int sum_f = 0;
    for (int i = 0; i < R; ++i) {
        sum_f += (f[i] != 0);
    }

    int res = 0;
    const int base = R - sum_f;

    for (int j0 = 0; j0 < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j0));

        vint32m1_t sum_sen_v = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t sum_and_v = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < R; ++i) {
            const int fb = (f[i] != 0);
            const int *row = sen + (size_t)i * (size_t)C + (size_t)j0;

            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)row, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vs, 0, vl);
            vint32m1_t s01 = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);

            sum_sen_v = __riscv_vadd_vv_i32m1(sum_sen_v, s01, vl);
            if (fb) {
                sum_and_v = __riscv_vadd_vv_i32m1(sum_and_v, s01, vl);
            }
        }

        vint32m1_t base_v = __riscv_vmv_v_x_i32m1((int32_t)base, vl);
        vint32m1_t cc_v = __riscv_vsub_vv_i32m1(base_v, sum_sen_v, vl);
        cc_v = __riscv_vadd_vv_i32m1(cc_v, __riscv_vsll_vx_i32m1(sum_and_v, 1, vl), vl);

        vint32m1_t R_v = __riscv_vmv_v_x_i32m1((int32_t)R, vl);
        vint32m1_t R_minus_cc = __riscv_vsub_vv_i32m1(R_v, cc_v, vl);
        vbool32_t maj = __riscv_vmsgt_vv_i32m1_b32(cc_v, R_minus_cc, vl);

        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(vzero, cc_v, maj, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(contrib, vzero, vl);
        res += (int)__riscv_vmv_x_s_i32m1_i32(red);

        j0 += (int)vl;
    }

    return res;
}
