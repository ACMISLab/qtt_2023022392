/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7297
 * Dataset record id: teacher::codenet_ae6e7b49ae706519_variant_b::grounded_direct_v1
 * sample_id: codenet_ae6e7b49ae706519_variant_b
 * split: test
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int collect_hotspot_neighbors(const float *matrix, int rows, int cols, int start_row, int start_col, float threshold, float *neighbor_sums) {
    if (!matrix || !neighbor_sums || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (start_row < 0) start_row = 0;
    if (start_row >= rows) return 0;
    if (start_col < 0) start_col = 0;

    int hit_count = 0;

    for (int r = start_row; r < rows; ++r) {
        int c_begin = (r == start_row) ? start_col : 0;
        if (c_begin >= cols) {
            continue;
        }

        for (int c = c_begin; c < cols; ++c) {
            if (matrix[r * cols + c] > threshold) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                float sum = 0.0f;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += matrix[rr * cols + cc];
                    }
                }

                neighbor_sums[hit_count++] = sum;
                break;
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_hotspot_neighbors(const float *matrix, int rows, int cols, int start_row, int start_col, float threshold, float *neighbor_sums)
{
    if (!matrix || !neighbor_sums || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (start_row < 0) start_row = 0;
    if (start_row >= rows) return 0;
    if (start_col < 0) start_col = 0;

    int hit_count = 0;

    for (int r = start_row; r < rows; ++r) {
        int c_begin = (r == start_row) ? start_col : 0;
        if (c_begin >= cols) {
            continue;
        }

        int found_col = -1;
        size_t c = (size_t)c_begin;
        size_t remaining = (size_t)cols - c;
        const float *row_ptr = matrix + (size_t)r * (size_t)cols + c;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr, vl);
            vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(v, threshold, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                found_col = (int)(c + (size_t)first);
                break;
            }
            row_ptr += vl;
            c += vl;
            remaining -= vl;
        }

        if (found_col >= 0) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (found_col > 0) ? (found_col - 1) : found_col;
            int c1 = (found_col + 1 < cols) ? (found_col + 1) : found_col;

            float sum = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                const float *p = matrix + (size_t)rr * (size_t)cols + (size_t)c0;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += *p++;
                }
            }

            neighbor_sums[hit_count++] = sum;
        }
    }

    return hit_count;
}
