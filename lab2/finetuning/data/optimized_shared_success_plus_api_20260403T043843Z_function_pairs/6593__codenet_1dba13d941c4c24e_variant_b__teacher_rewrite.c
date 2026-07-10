/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6593
 * Dataset record id: teacher::codenet_1dba13d941c4c24e_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1dba13d941c4c24e_variant_b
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
int count_matching_2x2_blocks(const int *matrix, int rows, int cols, int target_sum) {
    int count = 0;
    int r, c;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (r = 0; r < rows - 1; r++) {
        const int *row0 = matrix + r * cols;
        const int *row1 = row0 + cols;
        for (c = 0; c < cols - 1; c++) {
            int block_sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            if (block_sum == target_sum) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_2x2_blocks(const int *matrix, int rows, int cols, int target_sum)
{
    int count = 0;
    int r;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    {
        for (r = 0; r < rows - 1; r++) {
            const int *row0 = matrix + r * cols;
            const int *row1 = row0 + cols;
            int c = 0;
            int limit = cols - 1;
            size_t vlmax = __riscv_vsetvlmax_e32m1();
            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

            while (c < limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
                vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
                vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sum, target_sum, vl);
                vuint32m1_t vzeros = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t vone_or_zero = __riscv_vmerge_vxm_u32m1(vzeros, 1u, m, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, vone_or_zero, vl);

                c += (int)vl;
            }

            vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vlmax);
            count += (int)__riscv_vmv_x_s_u32m1_u32(vred);
        }
    }

    return count;
}
