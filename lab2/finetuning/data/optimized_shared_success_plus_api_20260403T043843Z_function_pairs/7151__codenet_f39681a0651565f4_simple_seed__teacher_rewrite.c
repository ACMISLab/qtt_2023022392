/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7151
 * Dataset record id: teacher::codenet_f39681a0651565f4_simple_seed::grounded_direct_v1
 * sample_id: codenet_f39681a0651565f4_simple_seed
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
int maximize_column_ones(const int *matrix, const int *flip_row, int rows, int cols) {
    int total = 0;
    for (int c = 0; c < cols; ++c) {
        int ones = 0;
        for (int r = 0; r < rows; ++r) {
            ones += (matrix[r * cols + c] ^ (flip_row[r] & 1)) & 1;
        }
        total += (ones > rows - ones) ? ones : (rows - ones);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximize_column_ones(const int *matrix, const int *flip_row, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0;

    int total = 0;
    for (int c0 = 0; c0 < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

        const int *col_ptr = matrix + c0;
        for (int r = 0; r < rows; ++r) {
            int flip = flip_row[r] & 1;
            const int *row_ptr = col_ptr + r * cols;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
            v = __riscv_vxor_vx_i32m1(v, (int32_t)flip, vl);
            v = __riscv_vand_vx_i32m1(v, 1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
        }

        vint32m1_t vrows = __riscv_vmv_v_x_i32m1((int32_t)rows, vl);
        vint32m1_t zeros = __riscv_vsub_vv_i32m1(vrows, acc, vl);
        vint32m1_t best = __riscv_vmax_vv_i32m1(acc, zeros, vl);

        vint32m1_t red0 = __riscv_vmv_v_x_i32m1(0, vl);
        total += (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(best, red0, vl));

        c0 += (int)vl;
    }

    return total;
}
