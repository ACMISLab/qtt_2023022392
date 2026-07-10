/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1513
 * Dataset record id: teacher::codenet_361c4b2e92ccef8a_variant_b::grounded_direct_v1
 * sample_id: codenet_361c4b2e92ccef8a_variant_b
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
int count_rectangles_with_corner_sum(int rows, int cols, const int matrix[rows][cols], int k)
{
    int num = 0;

    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int top = 0; top < rows - 1; ++top) {
        for (int bottom = top + 1; bottom < rows; ++bottom) {
            for (int left = 0; left < cols - 1; ++left) {
                for (int right = left + 1; right < cols; ++right) {
                    int corner_sum = matrix[top][left]
                                   + matrix[top][right]
                                   + matrix[bottom][left]
                                   + matrix[bottom][right];
                    if (corner_sum == k) {
                        num++;
                    }
                }
            }
        }
    }

    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_rectangles_with_corner_sum(int rows, int cols, const int matrix[rows][cols], int k)
{
    int num = 0;

    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int top = 0; top < rows - 1; ++top) {
        const int32_t *top_row = (const int32_t *)matrix[top];
        for (int bottom = top + 1; bottom < rows; ++bottom) {
            const int32_t *bottom_row = (const int32_t *)matrix[bottom];

            for (int left = 0; left < cols - 1; ++left) {
                const int32_t target = (int32_t)k - (top_row[left] + bottom_row[left]);
                int right = left + 1;

                const int remaining = cols - right;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vl);
                const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
                const vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);

                while (right + (int)vl <= cols) {
                    const vint32m1_t vtop = __riscv_vle32_v_i32m1(top_row + right, vl);
                    const vint32m1_t vbot = __riscv_vle32_v_i32m1(bottom_row + right, vl);
                    const vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbot, vl);
                    const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    const vuint32m1_t vinc = __riscv_vmerge_vvm_u32m1(vzero, vone, meq, vl);
                    vcount = __riscv_vadd_vv_u32m1(vcount, vinc, vl);
                    right += (int)vl;
                }

                const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcount, vzero, vl);
                num += (int)__riscv_vmv_x_s_u32m1_u32(vsum);

                for (; right < cols; ++right) {
                    if ((top_row[right] + bottom_row[right]) == target) {
                        num++;
                    }
                }
            }
        }
    }

    return num;
}
