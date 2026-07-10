/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0394
 * Dataset record id: teacher::codenet_079f85b1284ecf57_variant_b::grounded_direct_v1
 * sample_id: codenet_079f85b1284ecf57_variant_b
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
int count_rect_corner_sums(const int *matrix, int rows, int cols, int target)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    for (int top = 0; top < rows - 1; ++top) {
        for (int left = 0; left < cols - 1; ++left) {
            for (int bottom = top + 1; bottom < rows; ++bottom) {
                int top_base = top * cols;
                int bottom_base = bottom * cols;
                for (int right = left + 1; right < cols; ++right) {
                    int sum = matrix[top_base + left]
                            + matrix[top_base + right]
                            + matrix[bottom_base + left]
                            + matrix[bottom_base + right];
                    if (sum == target) {
                        ++count;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_rect_corner_sums(const int *matrix, int rows, int cols, int target)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;

    for (int top = 0; top < rows - 1; ++top) {
        int top_base = top * cols;
        for (int left = 0; left < cols - 1; ++left) {
            int top_left = matrix[top_base + left];
            for (int bottom = top + 1; bottom < rows; ++bottom) {
                int bottom_base = bottom * cols;
                int base_sum = top_left + matrix[bottom_base + left];
                int right_start = left + 1;
                int remaining = cols - right_start;
                int offset = 0;

                while (offset < remaining) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - offset));
                    const int *top_ptr = matrix + top_base + right_start + offset;
                    const int *bottom_ptr = matrix + bottom_base + right_start + offset;
                    vint32m1_t top_vec = __riscv_vle32_v_i32m1(top_ptr, vl);
                    vint32m1_t bottom_vec = __riscv_vle32_v_i32m1(bottom_ptr, vl);
                    vint32m1_t sum_vec = __riscv_vadd_vv_i32m1(top_vec, bottom_vec, vl);
                    sum_vec = __riscv_vadd_vx_i32m1(sum_vec, base_sum, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sum_vec, target, vl);
                    count += (int)__riscv_vcpop_m_b32(m, vl);

                    offset += (int)vl;
                }
            }
        }
    }

    return count;
}
