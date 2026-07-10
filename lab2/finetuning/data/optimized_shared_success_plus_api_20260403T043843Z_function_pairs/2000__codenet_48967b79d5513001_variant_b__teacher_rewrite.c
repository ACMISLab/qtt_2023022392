/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2000
 * Dataset record id: teacher::codenet_48967b79d5513001_variant_b::grounded_direct_v1
 * sample_id: codenet_48967b79d5513001_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int find_target_with_max_neighborhood_sum(const int *matrix, int rows, int cols, int target, int radius, long long *best_sum_out) {
    int best_index = -1;
    long long best_sum = 0;
    int found = 0;

    if (rows <= 0 || cols <= 0 || radius < 0 || matrix == 0) {
        if (best_sum_out != 0) {
            *best_sum_out = 0;
        }
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (matrix[r * cols + c] == target) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = c - radius;
                int c1 = c + radius;
                long long sum = 0;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = matrix + rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += row_ptr[cc];
                    }
                }

                if (!found || sum > best_sum) {
                    found = 1;
                    best_sum = sum;
                    best_index = r * cols + c;
                }
            }
        }
    }

    if (best_sum_out != 0) {
        *best_sum_out = found ? best_sum : 0;
    }
    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_with_max_neighborhood_sum(const int *matrix, int rows, int cols, int target, int radius, long long *best_sum_out)
{
    int best_index = -1;
    long long best_sum = 0;
    int found = 0;

    if (rows <= 0 || cols <= 0 || radius < 0 || matrix == 0) {
        if (best_sum_out != 0) {
            *best_sum_out = 0;
        }
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (matrix[r * cols + c] == target) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = c - radius;
                int c1 = c + radius;
                long long sum = 0;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                int seg_len = c1 - c0 + 1;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = matrix + rr * cols + c0;

                    size_t vlmax = __riscv_vsetvl_e64m2((size_t)seg_len);
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                    int cc = 0;
                    while (cc < seg_len) {
                        size_t vl = __riscv_vsetvl_e64m2((size_t)(seg_len - cc));
                        vint32m1_t v32 = __riscv_vle32_v_i32m1(row_ptr + cc, vl);
                        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                        cc += (int)vl;
                    }

                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                    int64_t partial_buf[1];
                    size_t vl1 = __riscv_vsetvl_e64m1(1);
                    __riscv_vse64_v_i64m1(partial_buf, vred, vl1);
                    sum += (long long)partial_buf[0];
                }

                if (!found || sum > best_sum) {
                    found = 1;
                    best_sum = sum;
                    best_index = r * cols + c;
                }
            }
        }
    }

    if (best_sum_out != 0) {
        *best_sum_out = found ? best_sum : 0;
    }
    return best_index;
}
