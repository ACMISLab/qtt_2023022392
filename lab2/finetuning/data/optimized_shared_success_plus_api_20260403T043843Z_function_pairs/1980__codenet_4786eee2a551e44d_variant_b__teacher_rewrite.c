/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1980
 * Dataset record id: teacher::codenet_4786eee2a551e44d_variant_b::grounded_direct_v1
 * sample_id: codenet_4786eee2a551e44d_variant_b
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
int matrix_neighborhood_sieve(int rows, int cols, const int input[rows][cols], int keep[rows][cols], int threshold)
{
    int survivors = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            keep[i][j] = (input[i][j] > 0) ? 1 : 0;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            if (keep[i][j] == 0) {
                continue;
            }

            int local_sum = 0;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    local_sum += input[i + di][j + dj];
                }
            }

            if (local_sum < threshold) {
                keep[i][j] = 0;
                continue;
            }

            survivors++;

            int row_step = i + 1;
            int col_step = j + 1;

            for (int r = i + row_step; r < rows; r += row_step) {
                keep[r][j] = 0;
            }
            for (int c = j + col_step; c < cols; c += col_step) {
                keep[i][c] = 0;
            }
        }
    }

    return survivors;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_sieve(int rows, int cols, const int input[rows][cols], int keep[rows][cols], int threshold)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int survivors = 0;

    const int total = rows * cols;
    const int *in_ptr = &input[0][0];
    int *keep_ptr = &keep[0][0];

    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in_ptr + idx), vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vin, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vkeep = __riscv_vmerge_vxm_i32m1(vzero, 1, m_pos, vl);
        __riscv_vse32_v_i32m1((int32_t *)(keep_ptr + idx), vkeep, vl);
        idx += (int)vl;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            if (keep[i][j] == 0) {
                continue;
            }

            size_t vl = __riscv_vsetvl_e32m1(3);
            vint32m1_t r0 = __riscv_vle32_v_i32m1(&input[i - 1][j - 1], vl);
            vint32m1_t r1 = __riscv_vle32_v_i32m1(&input[i][j - 1], vl);
            vint32m1_t r2 = __riscv_vle32_v_i32m1(&input[i + 1][j - 1], vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(r0, r1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, r2, vl);

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(sumv, vinit, vl);
            int local_sum = (int)__riscv_vmv_x_s_i32m1_i32(red);

            if (local_sum < threshold) {
                keep[i][j] = 0;
                continue;
            }

            survivors++;

            int row_step = i + 1;
            int col_step = j + 1;

            for (int r = i + row_step; r < rows; r += row_step) {
                keep[r][j] = 0;
            }
            for (int c = j + col_step; c < cols; c += col_step) {
                keep[i][c] = 0;
            }
        }
    }

    return survivors;
}
