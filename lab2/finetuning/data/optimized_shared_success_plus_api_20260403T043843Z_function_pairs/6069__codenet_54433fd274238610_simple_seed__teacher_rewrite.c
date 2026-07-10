/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6069
 * Dataset record id: teacher::codenet_54433fd274238610_simple_seed::whitelist_strict_v1
 * sample_id: codenet_54433fd274238610_simple_seed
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
int compute_column_majority_sum(int R, int C, const int board[R][C]) {
    int sum = 0;
    for (int i = 0; i < C; ++i) {
        int col = 0;
        for (int j = 0; j < R; ++j) {
            if (board[j][i]) {
                col++;
            }
        }
        sum += (col > (R - col)) ? col : (R - col);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_majority_sum(int R, int C, const int board[R][C]) {
    if (R <= 0 || C <= 0) {
        return 0;
    }

    size_t remaining = (size_t)C;
    size_t offset = 0;

    size_t vlmax = __riscv_vsetvl_e32m4(remaining);
    vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m4(remaining);
        vint32m4_t vcnt = __riscv_vmv_v_x_i32m4(0, vl);

        for (int j = 0; j < R; ++j) {
            const int32_t *row = (const int32_t *)board[j];
            vint32m4_t v = __riscv_vle32_v_i32m4(row + offset, vl);
            vbool8_t m = __riscv_vmsne_vx_i32m4_b8(v, 0, vl);
            vcnt = __riscv_vadd_vx_i32m4_m(m, vcnt, 1, vl);
        }

        vint32m4_t vother = __riscv_vrsub_vx_i32m4(vcnt, R, vl);
        vint32m4_t vmaj = __riscv_vmax_vv_i32m4(vcnt, vother, vl);
        vsum = __riscv_vadd_vv_i32m4(vsum, vmaj, vl);

        offset += vl;
        remaining -= vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
