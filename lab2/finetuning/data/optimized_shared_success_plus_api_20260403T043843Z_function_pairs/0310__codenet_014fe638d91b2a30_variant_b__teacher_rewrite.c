/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0310
 * Dataset record id: teacher::codenet_014fe638d91b2a30_variant_b::grounded_direct_v1
 * sample_id: codenet_014fe638d91b2a30_variant_b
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
int find_max_block_sum_location(const int *matrix, int rows, int cols, int block_h, int block_w, int *best_row, int *best_col) {
    if (!matrix || !best_row || !best_col) return -1;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return -1;
    if (block_h > rows || block_w > cols) return -1;

    long long best_sum = -9223372036854775807LL;
    int br = 0, bc = 0;

    for (int r = 0; r <= rows - block_h; ++r) {
        for (int c = 0; c <= cols - block_w; ++c) {
            long long current_sum = 0;
            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                for (int j = 0; j < block_w; ++j) {
                    current_sum += row_ptr[j];
                }
            }
            if (current_sum > best_sum) {
                best_sum = current_sum;
                br = r;
                bc = c;
            }
        }
    }

    *best_row = br;
    *best_col = bc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_block_sum_location(const int *matrix, int rows, int cols, int block_h, int block_w, int *best_row, int *best_col)
{
    if (!matrix || !best_row || !best_col) return -1;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return -1;
    if (block_h > rows || block_w > cols) return -1;

    long long best_sum = -9223372036854775807LL;
    int br = 0, bc = 0;

    size_t vlmax = __riscv_vsetvl_e32mf2((size_t)block_w);

    for (int r = 0; r <= rows - block_h; ++r) {
        for (int c = 0; c <= cols - block_w; ++c) {
            long long current_sum = 0;

            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (ptrdiff_t)(r + i) * cols + c;

                vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
                int j = 0;

                for (; j + (int)vlmax <= block_w; j += (int)vlmax) {
                    vint32mf2_t v = __riscv_vle32_v_i32mf2((const int32_t *)(row_ptr + j), vlmax);
                    vacc = __riscv_vadd_vv_i64m1(vacc, __riscv_vwadd_vx_i64m1(v, 0, vlmax), vlmax);
                }

                {
                    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                    int64_t tmp[1];
                    __riscv_vse64_v_i64m1(tmp, vred, 1);
                    current_sum += (long long)tmp[0];
                }

                int rem = block_w - j;
                if (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32mf2((size_t)rem);
                    vint32mf2_t v = __riscv_vle32_v_i32mf2((const int32_t *)(row_ptr + j), vl);
                    vint64m1_t v64 = __riscv_vwadd_vx_i64m1(v, 0, vl);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(v64, __riscv_vmv_v_x_i64m1(0, vl), vl);
                    int64_t tmp[1];
                    __riscv_vse64_v_i64m1(tmp, vred, 1);
                    current_sum += (long long)tmp[0];
                }
            }

            if (current_sum > best_sum) {
                best_sum = current_sum;
                br = r;
                bc = c;
            }
        }
    }

    *best_row = br;
    *best_col = bc;
    return 0;
}
