/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6449
 * Dataset record id: teacher::codenet_1342ec7c32624743_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1342ec7c32624743_variant_b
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
int matrix_neighbor_lis_score(const int *matrix, int rows, int cols, int stride, int *tails) {
    if (!matrix || !tails || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int total_score = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * stride;
        const int *up_ptr = (r > 0) ? (matrix + (r - 1) * stride) : 0;
        const int *down_ptr = (r + 1 < rows) ? (matrix + (r + 1) * stride) : 0;

        int lis_len = 0;

        for (int c = 0; c < cols; ++c) {
            int mixed = row_ptr[c] * 2;
            if (up_ptr) mixed += up_ptr[c];
            if (down_ptr) mixed += down_ptr[c];
            if (c > 0) mixed += row_ptr[c - 1];
            if (c + 1 < cols) mixed += row_ptr[c + 1];

            int lo = 0;
            int hi = lis_len;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (tails[mid] < mixed) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            tails[lo] = mixed;
            if (lo == lis_len) {
                ++lis_len;
            }
        }

        total_score += lis_len;
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_lis_score(const int *matrix, int rows, int cols, int stride, int *tails)
{
    if (!matrix || !tails || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int total_score = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * stride;
        const int *up_ptr = (r > 0) ? (matrix + (r - 1) * stride) : 0;
        const int *down_ptr = (r + 1 < rows) ? (matrix + (r + 1) * stride) : 0;

        int lis_len = 0;

        for (int c = 0; c < cols; ++c) {
            int mixed = row_ptr[c] * 2;
            if (up_ptr) mixed += up_ptr[c];
            if (down_ptr) mixed += down_ptr[c];
            if (c > 0) mixed += row_ptr[c - 1];
            if (c + 1 < cols) mixed += row_ptr[c + 1];

            int insert = lis_len;
            int i = 0;
            while (i < lis_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(lis_len - i));
                vint32m1_t vtails = __riscv_vle32_v_i32m1((const int32_t *)(tails + i), vl);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vtails, mixed, vl);
                long first = __riscv_vfirst_m_b32(m_ge, vl);
                if (first >= 0) {
                    insert = i + (int)first;
                    break;
                }
                i += (int)vl;
            }

            tails[insert] = mixed;
            if (insert == lis_len) {
                ++lis_len;
            }
        }

        total_score += lis_len;
    }

    return total_score;
}
