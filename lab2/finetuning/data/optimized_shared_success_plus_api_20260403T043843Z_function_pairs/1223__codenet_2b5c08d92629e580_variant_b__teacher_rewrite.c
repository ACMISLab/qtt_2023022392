/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1223
 * Dataset record id: teacher::codenet_2b5c08d92629e580_variant_b::grounded_direct_v1
 * sample_id: codenet_2b5c08d92629e580_variant_b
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
long long count_increasing_jumps_2d(int rows, int cols, const int grid[rows][cols], int max_step) {
    if (rows <= 0 || cols <= 0 || max_step <= 0) {
        return 0;
    }

    long long dp[rows][cols];

    for (int i = rows - 1; i >= 0; --i) {
        for (int j = cols - 1; j >= 0; --j) {
            long long ways = 1;

            int row_end = i + max_step;
            if (row_end >= rows) {
                row_end = rows - 1;
            }
            for (int r = i + 1; r <= row_end; ++r) {
                if (grid[r][j] > grid[i][j]) {
                    ways += dp[r][j];
                }
            }

            int col_end = j + max_step;
            if (col_end >= cols) {
                col_end = cols - 1;
            }
            for (int c = j + 1; c <= col_end; ++c) {
                if (grid[i][c] > grid[i][j]) {
                    ways += dp[i][c];
                }
            }

            dp[i][j] = ways;
        }
    }

    return dp[0][0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_jumps_2d(int rows, int cols, const int grid[rows][cols], int max_step)
{
    if (rows <= 0 || cols <= 0 || max_step <= 0) {
        return 0;
    }

    long long dp[rows][cols];

    const ptrdiff_t grid_row_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
    const ptrdiff_t dp_row_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(long long);
    const size_t vlmax = __riscv_vsetvlmax_e64m2();
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);

    for (int i = rows - 1; i >= 0; --i) {
        for (int j = cols - 1; j >= 0; --j) {
            long long ways = 1;
            const int base = grid[i][j];

            int row_end = i + max_step;
            if (row_end >= rows) {
                row_end = rows - 1;
            }
            if (row_end > i) {
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                int r = i + 1;
                while (r <= row_end) {
                    const size_t avl = (size_t)(row_end - r + 1);
                    const size_t vl = __riscv_vsetvl_e32m1(avl);

                    const int *gptr = &grid[r][j];
                    const vint32m1_t vg = __riscv_vlse32_v_i32m1(gptr, grid_row_stride, vl);
                    const vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vg, base, vl);

                    (void)__riscv_vsetvl_e64m2(vl);
                    const int64_t *dpptr = (const int64_t *)&dp[r][j];
                    const vint64m2_t vdp = __riscv_vlse64_v_i64m2(dpptr, dp_row_stride, vl);
                    vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vdp, vl);

                    r += (int)vl;
                }
                const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                ways += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            }

            int col_end = j + max_step;
            if (col_end >= cols) {
                col_end = cols - 1;
            }
            if (col_end > j) {
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                int c = j + 1;
                while (c <= col_end) {
                    const size_t avl = (size_t)(col_end - c + 1);
                    const size_t vl = __riscv_vsetvl_e32m1(avl);

                    const vint32m1_t vg = __riscv_vle32_v_i32m1(&grid[i][c], vl);
                    const vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vg, base, vl);

                    (void)__riscv_vsetvl_e64m2(vl);
                    const vint64m2_t vdp = __riscv_vle64_v_i64m2((const int64_t *)&dp[i][c], vl);
                    vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vdp, vl);

                    c += (int)vl;
                }
                const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                ways += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            }

            dp[i][j] = ways;
        }
    }

    return dp[0][0];
}
