/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1575
 * Dataset record id: teacher::codenet_38297c5c21f98c29_variant_b::grounded_direct_v1
 * sample_id: codenet_38297c5c21f98c29_variant_b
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
int count_rectangle_corner_sums(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    for (int top = 0; top < rows - 1; ++top) {
        const int *top_row = matrix + top * cols;
        for (int left = 0; left < cols - 1; ++left) {
            for (int bottom = top + 1; bottom < rows; ++bottom) {
                const int *bottom_row = matrix + bottom * cols;
                for (int right = left + 1; right < cols; ++right) {
                    int sum = top_row[left] + top_row[right] + bottom_row[left] + bottom_row[right];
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
int count_rectangle_corner_sums(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int top = 0; top < rows - 1; ++top) {
        const int *top_row = matrix + (size_t)top * (size_t)cols;

        for (int left = 0; left < cols - 1; ++left) {
            const int top_left = top_row[left];

            for (int bottom = top + 1; bottom < rows; ++bottom) {
                const int *bottom_row = matrix + (size_t)bottom * (size_t)cols;
                const int base = top_left + bottom_row[left];

                int right = left + 1;
                while (right + (int)vlmax <= cols) {
                    vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)(top_row + right), vlmax);
                    vint32m1_t vbot = __riscv_vle32_v_i32m1((const int32_t *)(bottom_row + right), vlmax);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbot, vlmax);
                    vsum = __riscv_vadd_vx_i32m1(vsum, (int32_t)base, vlmax);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vlmax);
                    vcount = __riscv_vadd_vv_i32m1(vcount, vhit, vlmax);
                    right += (int)vlmax;
                }

                while (right < cols) {
                    int sum = top_row[left] + top_row[right] + bottom_row[left] + bottom_row[right];
                    count += (sum == target);
                    right++;
                }
            }
        }
    }

    vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    int32_t out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(out, vreduced, vl1);
    count += (int)out[0];

    return count;
}
