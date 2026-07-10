/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6044
 * Dataset record id: teacher::codenet_3d520a38fc510077_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3d520a38fc510077_simple_seed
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
int count_column_majority_ones(int R, int C, const int osen[R][C]) {
    int val = 0;
    for (int i = 0; i < C; i++) {
        int count = 0;
        for (int j = 0; j < R; j++) {
            if (osen[j][i] == 0) {
                count++;
            }
        }
        if (count <= R / 2) {
            val += (R - count);
        }
    }
    return val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_column_majority_ones(int R, int C, const int osen[R][C])
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int val = 0;
    const int half = R / 2;

    for (int col0 = 0; col0 < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - col0));
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < R; ++r) {
            const int32_t *row = (const int32_t *)&osen[r][col0];
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vcount = __riscv_vadd_vx_i32m1_m(is_zero, vcount, 1, vl);
        }

        vbool32_t majority = __riscv_vmsle_vx_i32m1_b32(vcount, half, vl);

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vones = __riscv_vsub_vv_i32m1(vR, vcount, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vones_masked = __riscv_vadd_vv_i32m1_m(majority, vzero, vones, vl);

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vones_masked, vzero, vl);
        val += __riscv_vmv_x_s_i32m1_i32(vsum);

        col0 += (int)vl;
    }

    return val;
}
