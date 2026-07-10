/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0319
 * Dataset record id: teacher::codenet_02240115c367c3e9_variant_b::grounded_direct_v1
 * sample_id: codenet_02240115c367c3e9_variant_b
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
int count_corner_quadruples_eq(const int *matrix, int rows, int cols, int n) {
    int sum = 0;
    for (int top = 0; top < rows; ++top) {
        for (int left = 0; left < cols; ++left) {
            for (int bottom = top + 1; bottom < rows; ++bottom) {
                for (int right = left + 1; right < cols; ++right) {
                    int quad = matrix[top * cols + left]
                             + matrix[top * cols + right]
                             + matrix[bottom * cols + left]
                             + matrix[bottom * cols + right];
                    if (top + left + bottom + right + quad == n) {
                        ++sum;
                    }
                }
            }
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_corner_quadruples_eq(const int *matrix, int rows, int cols, int n)
{
    int sum = 0;
    for (int top = 0; top < rows; ++top) {
        const int *top_row = matrix + top * cols;
        for (int left = 0; left < cols; ++left) {
            int tl = top_row[left];
            int right_start = left + 1;
            if (right_start >= cols) {
                continue;
            }

            for (int bottom = top + 1; bottom < rows; ++bottom) {
                const int *bottom_row = matrix + bottom * cols;
                int bl = bottom_row[left];
                int base_no_right = top + left + bottom + tl + bl;
                int right = right_start;

                while (right < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - right));
                    vint32m1_t vtop = __riscv_vle32_v_i32m1(top_row + right, vl);
                    vint32m1_t vbottom = __riscv_vle32_v_i32m1(bottom_row + right, vl);
                    vint32m1_t vexpr = __riscv_vadd_vv_i32m1(vtop, vbottom, vl);
                    vexpr = __riscv_vadd_vx_i32m1(vexpr, base_no_right + right, vl);
                    vuint32m1_t voff_u = __riscv_vid_v_u32m1(vl);
                    vint32m1_t voff = __riscv_vreinterpret_v_u32m1_i32m1(voff_u);
                    vexpr = __riscv_vadd_vv_i32m1(vexpr, voff, vl);

                    vbool32_t hit = __riscv_vmseq_vx_i32m1_b32(vexpr, n, vl);
                    sum += (int)__riscv_vcpop_m_b32(hit, vl);
                    right += (int)vl;
                }
            }
        }
    }
    return sum;
}
