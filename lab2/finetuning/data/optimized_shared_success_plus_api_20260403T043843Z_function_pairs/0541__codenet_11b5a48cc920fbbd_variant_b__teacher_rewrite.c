/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0541
 * Dataset record id: teacher::codenet_11b5a48cc920fbbd_variant_b::grounded_direct_v1
 * sample_id: codenet_11b5a48cc920fbbd_variant_b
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
int count_block_sums(const int *matrix, int rows, int cols, int target_sum) {
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r + 1 < rows; ++r) {
        const int *top = matrix + r * cols;
        const int *bottom = top + cols;
        for (int c = 0; c + 1 < cols; ++c) {
            int sum = top[c] + top[c + 1] + bottom[c] + bottom[c + 1];
            if (sum == target_sum) {
                count += 1;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_sums(const int *matrix, int rows, int cols, int target_sum)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    int width = cols - 1;

    for (int r = 0; r + 1 < rows; ++r) {
        const int *top = matrix + r * cols;
        const int *bottom = top + cols;
        int c = 0;

        while (c < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));

            vint32m1_t v_top0 = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t v_top1 = __riscv_vle32_v_i32m1(top + c + 1, vl);
            vint32m1_t v_bot0 = __riscv_vle32_v_i32m1(bottom + c, vl);
            vint32m1_t v_bot1 = __riscv_vle32_v_i32m1(bottom + c + 1, vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_top0, v_top1, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_bot0, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_bot1, vl);
            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(v_sum, target_sum, vl);
            count += (int)__riscv_vcpop_m_b32(match, vl);

            c += (int)vl;
        }
    }

    return count;
}
