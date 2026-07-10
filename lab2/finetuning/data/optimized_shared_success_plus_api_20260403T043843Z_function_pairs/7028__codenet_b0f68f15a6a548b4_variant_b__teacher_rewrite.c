/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7028
 * Dataset record id: teacher::codenet_b0f68f15a6a548b4_variant_b::grounded_direct_v1
 * sample_id: codenet_b0f68f15a6a548b4_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int largest_under_budget_block(const int *matrix, int rows, int cols, long k) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || k < 0) {
        return 0;
    }

    int best_area = 0;
    long col_accum[cols];
    int top = 0;

    while (top < rows) {
        int c = 0;
        while (c < cols) {
            col_accum[c] = 0;
            ++c;
        }

        int bottom = top;
        while (bottom < rows) {
            c = 0;
            while (c < cols) {
                col_accum[c] += (long)matrix[bottom * cols + c];
                ++c;
            }

            long window_sum = 0;
            int left = 0;
            int right = 0;
            while (right < cols) {
                window_sum += col_accum[right];
                while (left <= right && window_sum > k) {
                    window_sum -= col_accum[left];
                    ++left;
                }

                if (left <= right) {
                    int height = bottom - top + 1;
                    int width = right - left + 1;
                    int area = height * width;
                    if (area > best_area) {
                        best_area = area;
                    }
                }

                ++right;
            }

            ++bottom;
        }

        ++top;
    }

    return best_area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int largest_under_budget_block(const int *matrix, int rows, int cols, long k)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || k < 0) {
        return 0;
    }

    int best_area = 0;
    long col_accum[cols];
    int top = 0;

    while (top < rows) {
        int c = 0;
        while (c < cols) {
            col_accum[c] = 0;
            ++c;
        }

        int bottom = top;
        while (bottom < rows) {
            const int *row_ptr = matrix + bottom * cols;

            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint32mf2_t vrow32 = __riscv_vle32_v_i32mf2((const int32_t *)(row_ptr + c), vl);
                vint64m1_t vrow64 = __riscv_vwadd_vx_i64m1(vrow32, 0, vl);
                vint64m1_t vacc = __riscv_vle64_v_i64m1((const int64_t *)(col_accum + c), vl);
                vacc = __riscv_vadd_vv_i64m1(vacc, vrow64, vl);
                __riscv_vse64_v_i64m1((int64_t *)(col_accum + c), vacc, vl);
                c += (int)vl;
            }

            long window_sum = 0;
            int left = 0;
            int right = 0;
            while (right < cols) {
                window_sum += col_accum[right];
                while (left <= right && window_sum > k) {
                    window_sum -= col_accum[left];
                    ++left;
                }

                if (left <= right) {
                    int height = bottom - top + 1;
                    int width = right - left + 1;
                    int area = height * width;
                    if (area > best_area) {
                        best_area = area;
                    }
                }

                ++right;
            }

            ++bottom;
        }

        ++top;
    }

    return best_area;
}
