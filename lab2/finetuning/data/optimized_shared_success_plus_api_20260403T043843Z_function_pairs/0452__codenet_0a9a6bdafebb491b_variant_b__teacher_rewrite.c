/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0452
 * Dataset record id: teacher::codenet_0a9a6bdafebb491b_variant_b::grounded_direct_v1
 * sample_id: codenet_0a9a6bdafebb491b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_3x3_windows_with_sum(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r <= rows - 3; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            int sum = 0;
            for (int wr = 0; wr < 3; ++wr) {
                const int *row_ptr = matrix + (r + wr) * cols + c;
                for (int wc = 0; wc < 3; ++wc) {
                    sum += row_ptr[wc];
                }
            }
            if (sum == target) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_3x3_windows_with_sum(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    int max_r = rows - 2;
    int max_c = cols - 2;

    for (int r = 0; r < max_r; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = row0 + cols;
        const int *row2 = row1 + cols;
        int c = 0;

        while (c < max_c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_c - c));

            vint32m1_t sum = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 2), vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 2), vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 1), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 2), vl), vl);
            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(sum, target, vl);
            count += (int)__riscv_vcpop_m_b32(match, vl);

            c += (int)vl;
        }
    }

    return count;
}
