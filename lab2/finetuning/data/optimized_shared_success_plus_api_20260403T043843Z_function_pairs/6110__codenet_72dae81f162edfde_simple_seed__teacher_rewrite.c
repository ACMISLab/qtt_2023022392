/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6110
 * Dataset record id: teacher::codenet_72dae81f162edfde_simple_seed::whitelist_strict_v1
 * sample_id: codenet_72dae81f162edfde_simple_seed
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
int score_if_complete(const int *a, int R, int C, int row) {
    if (row == R) {
        int res = 0;
        for (int c = 0; c < C; c++) {
            int count = 0;
            for (int r = 0; r < R; r++) {
                if (a[r * C + c] != 0) {
                    count++;
                }
            }
            res += (count > (R - count)) ? count : (R - count);
        }
        return res;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_if_complete(const int *a, int R, int C, int row)
{
    if (row != R) {
        return 0;
    }
    if (R <= 0 || C <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int c = 0; c < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - c));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        const int *p = a + c;
        for (int r = 0; r < R; ++r) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(
                vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vl), vl);
            p += C;
        }

        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, __riscv_vsub_vv_i32m1(vR, vcnt, vl), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);

        c += (int)vl;
    }

    vint32m1_t vtot =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vtot);
}
