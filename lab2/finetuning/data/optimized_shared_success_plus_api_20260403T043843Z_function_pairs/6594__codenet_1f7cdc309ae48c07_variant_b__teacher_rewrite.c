/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6594
 * Dataset record id: teacher::codenet_1f7cdc309ae48c07_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1f7cdc309ae48c07_variant_b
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
int count_target_2x2_blocks(int rows, int cols, const int matrix[rows][cols], int target_sum)
{
    int count = 0;
    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int block_sum = 0;
            for (int br = 0; br < 2; ++br) {
                for (int bc = 0; bc < 2; ++bc) {
                    block_sum += matrix[r + br][c + bc];
                }
            }
            if (block_sum == target_sum) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_blocks(int rows, int cols, const int matrix[rows][cols], int target_sum)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int limit = cols - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix[r];
        const int *row1 = matrix[r + 1];
        int c = 0;

        while (c < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, (int32_t)target_sum, vl);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, vred, 1);
    return (int)total;
}
