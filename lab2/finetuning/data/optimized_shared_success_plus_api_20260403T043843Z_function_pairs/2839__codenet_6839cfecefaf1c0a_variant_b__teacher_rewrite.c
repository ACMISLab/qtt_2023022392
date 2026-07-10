/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2839
 * Dataset record id: teacher::codenet_6839cfecefaf1c0a_variant_b::grounded_direct_v1
 * sample_id: codenet_6839cfecefaf1c0a_variant_b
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
int count_corner_sum_rectangles(const int *matrix, int rows, int cols, int target) {
    int counter = 0;
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int top = 0; top < rows - 1; ++top) {
        int top_base = top * cols;
        for (int left = 0; left < cols - 1; ++left) {
            int top_left = matrix[top_base + left];
            for (int bottom = top + 1; bottom < rows; ++bottom) {
                const int *bottom_row = matrix + bottom * cols;
                for (int right = left + 1; right < cols; ++right) {
                    int sum = top_left
                            + matrix[top_base + right]
                            + bottom_row[left]
                            + bottom_row[right];
                    if (sum == target) {
                        counter++;
                    }
                }
            }
        }
    }

    return counter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_corner_sum_rectangles(const int *matrix, int rows, int cols, int target)
{
    int counter = 0;
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int top = 0; top < rows - 1; ++top) {
        int top_base = top * cols;
        const int *top_row = matrix + top_base;

        for (int left = 0; left < cols - 1; ++left) {
            int top_left = top_row[left];

            for (int bottom = top + 1; bottom < rows; ++bottom) {
                const int *bottom_row = matrix + bottom * cols;
                int constant_part = top_left + bottom_row[left];

                int right = left + 1;
                int remaining = cols - right;
                if (remaining <= 0) {
                    continue;
                }

                vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

                int right_vec = right;
                for (; remaining >= (int)vlmax; remaining -= (int)vlmax, right_vec += (int)vlmax) {
                    vint32m1_t vtop = __riscv_vle32_v_i32m1(top_row + right_vec, vlmax);
                    vint32m1_t vbottom = __riscv_vle32_v_i32m1(bottom_row + right_vec, vlmax);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbottom, vlmax);
                    vsum = __riscv_vadd_vx_i32m1(vsum, constant_part, vlmax);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
                    vint32m1_t vinc = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vinc = __riscv_vmerge_vxm_i32m1(vinc, 1, meq, vlmax);
                    vcnt_acc = __riscv_vadd_vv_i32m1(vcnt_acc, vinc, vlmax);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                counter += __riscv_vmv_x_s_i32m1_i32(
                    __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax));

                for (int r = right_vec; r < cols; ++r) {
                    int sum = constant_part + top_row[r] + bottom_row[r];
                    if (sum == target) {
                        ++counter;
                    }
                }
            }
        }
    }

    return counter;
}
