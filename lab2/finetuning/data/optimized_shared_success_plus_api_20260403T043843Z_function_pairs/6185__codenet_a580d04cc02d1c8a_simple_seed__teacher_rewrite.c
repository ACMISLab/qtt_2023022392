/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6185
 * Dataset record id: teacher::codenet_a580d04cc02d1c8a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a580d04cc02d1c8a_simple_seed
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
int compute_score(const int *f, const int *flag, int R, int C) {
    int res = 0;
    for (int i = 0; i < C; i++) {
        int tmp = 0;
        for (int j = 0; j < R; j++) {
            int v = f[j * C + i];
            if ((!v && flag[j]) || (v && !flag[j])) {
                tmp++;
            }
        }
        res += (tmp > (R - tmp)) ? tmp : (R - tmp);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_score(const int *f, const int *flag, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int res = 0;

    for (int i = 0; i < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
        for (int j = 0; j < R; j++) {
            size_t base = (size_t)j * (size_t)C + (size_t)i;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(f + base), vl);
            vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vbool32_t match = (flag[j] != 0) ? is_zero : __riscv_vmnot_m_b32(is_zero, vl);

            vcnt = __riscv_vadd_vx_i32m1_m(match, vcnt, 1, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vcnt, vl);
        vbool32_t gt = __riscv_vmsgt_vv_i32m1_b32(vcnt, vother, vl);
        vint32m1_t vmax = __riscv_vmerge_vvm_i32m1(vother, vcnt, gt, vl);

        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        res += __riscv_vmv_x_s_i32m1_i32(vred);

        i += (int)vl;
    }

    return res;
}
