/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7123
 * Dataset record id: teacher::codenet_d9ee851a751da25a_variant_b::grounded_direct_v1
 * sample_id: codenet_d9ee851a751da25a_variant_b
 * split: val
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
long long select_ranked_block_sum(const int *matrix, int rows, int cols, int stride,
                                  int block_h, int block_w, int rank,
                                  int *out_row, int *out_col,
                                  long long *ordered_sum, int *ordered_pos) {
    if (out_row) *out_row = -1;
    if (out_col) *out_col = -1;
    if (!matrix || !ordered_sum || !ordered_pos) return 0;
    if (rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) return 0;

    int win_rows = rows - block_h + 1;
    int win_cols = cols - block_w + 1;
    int count = 0;

    for (int r = 0; r < win_rows; ++r) {
        for (int c = 0; c < win_cols; ++c) {
            long long sum = 0;
            for (int br = 0; br < block_h; ++br) {
                int base = (r + br) * stride + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    sum += (long long)matrix[base + bc];
                }
            }

            int encoded = r * cols + c;
            int j = count - 1;
            while (j >= 0 && ordered_sum[j] > sum) {
                ordered_sum[j + 1] = ordered_sum[j];
                ordered_pos[j + 1] = ordered_pos[j];
                --j;
            }
            ordered_sum[j + 1] = sum;
            ordered_pos[j + 1] = encoded;
            ++count;
        }
    }

    if (count == 0) return 0;
    if (rank < 0) rank = 0;
    if (rank >= count) rank = count - 1;

    int pick = ordered_pos[rank];
    if (out_row) *out_row = pick / cols;
    if (out_col) *out_col = pick % cols;
    return ordered_sum[rank];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long select_ranked_block_sum(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int rank, int *out_row, int *out_col, long long *ordered_sum, int *ordered_pos)
{
    if (out_row) *out_row = -1;
    if (out_col) *out_col = -1;
    if (!matrix || !ordered_sum || !ordered_pos) return 0;
    if (rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) return 0;

    int win_rows = rows - block_h + 1;
    int win_cols = cols - block_w + 1;
    int count = 0;

    for (int r = 0; r < win_rows; ++r) {
        for (int c = 0; c < win_cols; ++c) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int br = 0; br < block_h; ++br) {
                const int *src = matrix + (r + br) * stride + c;
                int bc = 0;
                while (bc < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - bc));
                    vint32m1_t v = __riscv_vle32_v_i32m1(src + bc, vl);
                    vint64m2_t w = __riscv_vsext_vf2_i64m2(v, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
                    bc += (int)vl;
                }
            }

            size_t vlred = __riscv_vsetvl_e64m2(vlmax);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlred);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlred);
            long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

            int encoded = r * cols + c;
            int j = count - 1;
            while (j >= 0 && ordered_sum[j] > sum) {
                ordered_sum[j + 1] = ordered_sum[j];
                ordered_pos[j + 1] = ordered_pos[j];
                --j;
            }
            ordered_sum[j + 1] = sum;
            ordered_pos[j + 1] = encoded;
            ++count;
        }
    }

    if (count == 0) return 0;
    if (rank < 0) rank = 0;
    if (rank >= count) rank = count - 1;

    int pick = ordered_pos[rank];
    if (out_row) *out_row = pick / cols;
    if (out_col) *out_col = pick % cols;
    return ordered_sum[rank];
}
