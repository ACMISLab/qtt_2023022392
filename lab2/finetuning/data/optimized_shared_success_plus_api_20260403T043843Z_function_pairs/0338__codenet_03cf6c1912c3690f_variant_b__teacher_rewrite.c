/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0338
 * Dataset record id: teacher::codenet_03cf6c1912c3690f_variant_b::grounded_direct_v1
 * sample_id: codenet_03cf6c1912c3690f_variant_b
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
int neighborhood_sum_mask(int rows, int cols, const int grid[rows][cols], int mask[rows][cols], int limit) {
    int count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 0;
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        for (int c = 1; c + 1 < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += grid[r + dr][c + dc];
                }
            }
            if (sum >= limit) {
                mask[r][c] = 1;
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_sum_mask(int rows, int cols, const int grid[rows][cols], int mask[rows][cols], int limit)
{
    int count = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&mask[r][c], z, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        int c = 1;
        while (c + 1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t s00 = __riscv_vle32_v_i32m1(&grid[r - 1][c - 1], vl);
            vint32m1_t s01 = __riscv_vle32_v_i32m1(&grid[r - 1][c], vl);
            vint32m1_t s02 = __riscv_vle32_v_i32m1(&grid[r - 1][c + 1], vl);
            vint32m1_t s10 = __riscv_vle32_v_i32m1(&grid[r][c - 1], vl);
            vint32m1_t s11 = __riscv_vle32_v_i32m1(&grid[r][c], vl);
            vint32m1_t s12 = __riscv_vle32_v_i32m1(&grid[r][c + 1], vl);
            vint32m1_t s20 = __riscv_vle32_v_i32m1(&grid[r + 1][c - 1], vl);
            vint32m1_t s21 = __riscv_vle32_v_i32m1(&grid[r + 1][c], vl);
            vint32m1_t s22 = __riscv_vle32_v_i32m1(&grid[r + 1][c + 1], vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s00, s01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s22, vl);

            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(sum, limit, vl);
            vbool32_t ge = __riscv_vmnot_m_b32(lt, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&mask[r][c], vzero, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1_m(ge, &mask[r][c], vone, vl);
            count += (int)__riscv_vcpop_m_b32(ge, vl);

            c += (int)vl;
        }
    }

    return count;
}
