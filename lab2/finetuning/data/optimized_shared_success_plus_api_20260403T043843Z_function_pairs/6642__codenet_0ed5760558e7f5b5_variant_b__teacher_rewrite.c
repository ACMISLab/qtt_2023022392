/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6642
 * Dataset record id: teacher::codenet_0ed5760558e7f5b5_variant_b::grounded_direct_v1
 * sample_id: codenet_0ed5760558e7f5b5_variant_b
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
long long accumulate_block_sums_after_threshold(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    int r = 0;

    while (r < rows) {
        const int *row_ptr = matrix + r * cols;
        int low = 0;
        int high = cols - 1;
        int pivot = cols;

        while (low <= high) {
            int mid = low + (high - low) / 2;
            if (row_ptr[mid] >= threshold) {
                pivot = mid;
                high = mid - 1;
            } else {
                low = mid + 1;
            }
        }

        int c = pivot;
        int next_r = (r + 1 < rows) ? (r + 1) : r;
        const int *next_row_ptr = matrix + next_r * cols;

        while (c < cols) {
            int next_c = (c + 1 < cols) ? (c + 1) : c;
            int block_sum = row_ptr[c] + row_ptr[next_c] + next_row_ptr[c] + next_row_ptr[next_c];
            total += (long long)block_sum;
            c += 2;
        }

        r += 2;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_block_sums_after_threshold(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    for (int r = 0; r < rows; r += 2) {
        const int *row_ptr = matrix + (size_t)r * (size_t)cols;
        int low = 0;
        int high = cols - 1;
        int pivot = cols;

        while (low <= high) {
            int mid = low + (high - low) / 2;
            if (row_ptr[mid] >= threshold) {
                pivot = mid;
                high = mid - 1;
            } else {
                low = mid + 1;
            }
        }

        if (pivot < cols) {
            int next_r = (r + 1 < rows) ? (r + 1) : r;
            const int *next_row_ptr = matrix + (size_t)next_r * (size_t)cols;

            size_t remaining = (size_t)(cols - pivot);
            size_t pair_count = remaining >> 1;

            if (pair_count != 0) {
                size_t vlacc = __riscv_vsetvlmax_e32m1();
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlacc);
                ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(int));
                size_t idx = 0;
                while (idx < pair_count) {
                    size_t vl = __riscv_vsetvl_e32m1(pair_count - idx);

                    const int *p0 = row_ptr + (size_t)pivot + (idx << 1);
                    const int *p1 = next_row_ptr + (size_t)pivot + (idx << 1);

                    vint32m1_t a0 = __riscv_vlse32_v_i32m1(p0, stride, vl);
                    vint32m1_t a1 = __riscv_vlse32_v_i32m1(p0 + 1, stride, vl);
                    vint32m1_t b0 = __riscv_vlse32_v_i32m1(p1, stride, vl);
                    vint32m1_t b1 = __riscv_vlse32_v_i32m1(p1 + 1, stride, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, b0, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, b1, vl);

                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vsum, vl);
                    idx += vl;
                }

                vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(vacc, vzero64, vlacc);
                total += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
            }

            if ((remaining & 1u) != 0u) {
                int last = cols - 1;
                total += (long long)(row_ptr[last] + row_ptr[last] + next_row_ptr[last] +
                                     next_row_ptr[last]);
            }
        }
    }

    return total;
}
