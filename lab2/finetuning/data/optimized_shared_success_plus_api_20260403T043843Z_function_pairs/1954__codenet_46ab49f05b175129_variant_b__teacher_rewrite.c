/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1954
 * Dataset record id: teacher::codenet_46ab49f05b175129_variant_b::grounded_direct_v1
 * sample_id: codenet_46ab49f05b175129_variant_b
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
int blocked_halo_accumulate(const int *grid, int rows, int cols, int x, int block_size) {
    if (grid == 0 || rows <= 0 || cols <= 0 || x >= rows || block_size <= 0) {
        return 0;
    }

    int res = 0;
    for (int bi = x; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            int block_sum = 0;
            for (int i = bi; i < i_end; ++i) {
                int up = (i > 0) ? (i - 1) : i;
                int down = (i + 1 < rows) ? (i + 1) : i;

                for (int j = bj; j < j_end; ++j) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;

                    int center = grid[i * cols + j];
                    int vertical = grid[up * cols + j] + grid[down * cols + j];
                    int horizontal = grid[i * cols + left] + grid[i * cols + right];

                    block_sum += center * 2 + vertical + horizontal;
                }
            }
            res += block_sum;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_halo_accumulate(const int *grid, int rows, int cols, int x, int block_size)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || x >= rows || block_size <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    int res = 0;
    for (int bi = x; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            int block_sum = 0;
            for (int i = bi; i < i_end; ++i) {
                int up = (i > 0) ? (i - 1) : i;
                int down = (i + 1 < rows) ? (i + 1) : i;

                const int *row_i = grid + (unsigned long)i * (unsigned long)cols;
                const int *row_up = grid + (unsigned long)up * (unsigned long)cols;
                const int *row_down = grid + (unsigned long)down * (unsigned long)cols;

                int vec_start = bj < 1 ? 1 : bj;
                int vec_end = j_end > (cols - 1) ? (cols - 1) : j_end;

                for (int j = bj; j < vec_start; ++j) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;
                    int center = row_i[j];
                    int vertical = row_up[j] + row_down[j];
                    int horizontal = row_i[left] + row_i[right];
                    block_sum += center * 2 + vertical + horizontal;
                }

                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int j = vec_start;
                for (; j + (int)vlmax <= vec_end; j += (int)vlmax) {
                    size_t vl = vlmax;

                    vint32m1_t v_center = __riscv_vle32_v_i32m1(row_i + j, vl);
                    vint32m1_t v_up = __riscv_vle32_v_i32m1(row_up + j, vl);
                    vint32m1_t v_down = __riscv_vle32_v_i32m1(row_down + j, vl);
                    vint32m1_t v_left = __riscv_vle32_v_i32m1(row_i + (j - 1), vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(row_i + (j + 1), vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v_sum, vl);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                block_sum += __riscv_vmv_x_s_i32m1_i32(vtot);

                for (; j < vec_end; ++j) {
                    int center = row_i[j];
                    int vertical = row_up[j] + row_down[j];
                    int horizontal = row_i[j - 1] + row_i[j + 1];
                    block_sum += center * 2 + vertical + horizontal;
                }

                for (int j2 = vec_end; j2 < j_end; ++j2) {
                    int left = (j2 > 0) ? (j2 - 1) : j2;
                    int right = (j2 + 1 < cols) ? (j2 + 1) : j2;
                    int center = row_i[j2];
                    int vertical = row_up[j2] + row_down[j2];
                    int horizontal = row_i[left] + row_i[right];
                    block_sum += center * 2 + vertical + horizontal;
                }
            }
            res += block_sum;
        }
    }

    return res;
}
