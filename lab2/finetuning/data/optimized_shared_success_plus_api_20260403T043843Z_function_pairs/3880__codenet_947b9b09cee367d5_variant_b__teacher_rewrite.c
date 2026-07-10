/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3880
 * Dataset record id: teacher::codenet_947b9b09cee367d5_variant_b::grounded_direct_v1
 * sample_id: codenet_947b9b09cee367d5_variant_b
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
void accumulate_matrix_layers(int rows, int cols, int layers, int reach,
                              const int matrix[rows][cols],
                              long long dp[rows][layers + 1]) {
    if (rows <= 0 || cols <= 0 || layers < 0 || reach <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        long long base = 0;
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    base += matrix[rr][cc];
                }
            }
        }
        dp[r][0] = base;
    }

    for (int r = 0; r < rows; ++r) {
        for (int l = 1; l <= layers; ++l) {
            long long carry = 0;
            for (int back = 0; back < reach && back <= r; ++back) {
                carry += dp[r - back][l - 1];
            }

            int block_start = (r + l * 3) % cols;
            long long block = 0;
            for (int c = block_start; c < cols && c < block_start + 3; ++c) {
                block += matrix[r][c];
            }

            dp[r][l] = carry + block;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_matrix_layers(int rows, int cols, int layers, int reach, const int matrix[rows][cols], long long dp[rows][layers + 1])
{
    if (rows <= 0 || cols <= 0 || layers < 0 || reach <= 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    const vint64m1_t vzero_max = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        long long base = 0;
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int rr = r0; rr <= r1; ++rr) {
            int64_t row64[cols];
            for (int c = 0; c < cols; ++c) {
                row64[c] = (int64_t)matrix[rr][c];
            }

            vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t v = __riscv_vle64_v_i64m1(&row64[c], vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
                c += (int)vl;
            }

            (void)__riscv_vsetvl_e64m1(vlmax);
            vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero_max, vlmax);
            long long row_sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);

            if (cols == 1) {
                base += row_sum;
            } else {
                base += row_sum * 3LL - (long long)matrix[rr][0] - (long long)matrix[rr][cols - 1];
            }
        }

        dp[r][0] = base;
    }

    for (int r = 0; r < rows; ++r) {
        for (int l = 1; l <= layers; ++l) {
            int limit = (reach < (r + 1)) ? reach : (r + 1);
            long long carry = 0;

            if (limit > 0) {
                int64_t backbuf[limit];
                for (int back = 0; back < limit; ++back) {
                    backbuf[back] = (int64_t)dp[r - back][l - 1];
                }

                vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);
                for (int off = 0; off < limit; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - off));
                    vint64m1_t v = __riscv_vle64_v_i64m1(&backbuf[off], vl);
                    vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
                    off += (int)vl;
                }

                (void)__riscv_vsetvl_e64m1(vlmax);
                vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero_max, vlmax);
                carry = (long long)__riscv_vmv_x_s_i64m1_i64(red);
            }

            int block_start = (r + l * 3) % cols;
            long long block = 0;
            for (int c = block_start; c < cols && c < block_start + 3; ++c) {
                block += (long long)matrix[r][c];
            }

            dp[r][l] = carry + block;
        }
    }
}
