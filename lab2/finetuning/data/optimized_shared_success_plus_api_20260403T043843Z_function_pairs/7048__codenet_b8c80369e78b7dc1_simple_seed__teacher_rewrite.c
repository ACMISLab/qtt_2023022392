/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7048
 * Dataset record id: teacher::codenet_b8c80369e78b7dc1_simple_seed::grounded_direct_v1
 * sample_id: codenet_b8c80369e78b7dc1_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int calc_column_keep_score(const int *maze, int rows, int cols) {
    int total = 0;
    int limit = rows * cols;
    for (int c = 0; c < cols; ++c) {
        int col_sum = 0;
        for (int idx = c; idx < limit; idx += cols) {
            col_sum += maze[idx];
        }
        total += (col_sum >= rows - col_sum) ? col_sum : (rows - col_sum);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc_column_keep_score(const int *maze, int rows, int cols)
{
    int total = 0;
    if (cols <= 0) {
        return 0;
    }

    const int32_t *maze32 = (const int32_t *)maze;

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t colsum_v = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < rows; ++r) {
            const int32_t *p = maze32 + (ptrdiff_t)r * (ptrdiff_t)cols + c;
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            colsum_v = __riscv_vadd_vv_i32m1(colsum_v, v, vl);
        }

        vint32m1_t rows_v = __riscv_vmv_v_x_i32m1(rows, vl);
        vint32m1_t other_v = __riscv_vsub_vv_i32m1(rows_v, colsum_v, vl);
        vint32m1_t keep_v = __riscv_vmax_vv_i32m1(colsum_v, other_v, vl);

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(keep_v, acc0, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vsum);

        c += (int)vl;
    }

    return total;
}
