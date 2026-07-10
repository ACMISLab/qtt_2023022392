/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6218
 * Dataset record id: teacher::codenet_afe77be67f0ab2d6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_afe77be67f0ab2d6_simple_seed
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
int count_cookies(const int *m, int R, int C, int flg) {
    int cookies = 0;
    for (int i = 0; i < R; i++) {
        int tmp = 0;
        for (int j = 0; j < C; j++) {
            int v = m[j * R + i];
            if ((((flg & (1 << j)) == 0) && v == 0) || (((flg & (1 << j)) != 0) && v == 1)) {
                tmp++;
            }
        }
        cookies += (tmp > (C - tmp)) ? tmp : (C - tmp);
    }
    return cookies;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_cookies(const int *m, int R, int C, int flg)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    const int32_t *m32 = (const int32_t *)m;
    int cookies = 0;

    for (int i = 0; i < R;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(R - i));

        vint32m1_t tmp = __riscv_vmv_v_x_i32m1(0, vl);

        const int32_t *base = m32 + (size_t)i;
        size_t stride = (size_t)R;

        for (int j = 0; j < C; j++) {
            int expect = ((flg & (1 << j)) != 0) ? 1 : 0;
            const int32_t *col = base + (size_t)j * stride;

            vint32m1_t v = __riscv_vle32_v_i32m1(col, vl);
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, expect, vl);
            tmp = __riscv_vadd_vx_i32m1_m(m_eq, tmp, 1, vl);
        }

        vint32m1_t vC = __riscv_vmv_v_x_i32m1(C, vl);
        vint32m1_t vOther = __riscv_vsub_vv_i32m1(vC, tmp, vl);
        vint32m1_t vBest = __riscv_vmax_vv_i32m1(tmp, vOther, vl);

        vint32m1_t vZero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vSum = __riscv_vredsum_vs_i32m1_i32m1(vBest, vZero, vl);
        cookies += __riscv_vmv_x_s_i32m1_i32(vSum);

        i += (int)vl;
    }

    return cookies;
}
