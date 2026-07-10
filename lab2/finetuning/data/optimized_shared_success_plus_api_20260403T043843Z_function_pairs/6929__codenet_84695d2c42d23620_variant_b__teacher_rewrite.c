/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6929
 * Dataset record id: teacher::codenet_84695d2c42d23620_variant_b::grounded_direct_v1
 * sample_id: codenet_84695d2c42d23620_variant_b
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
int locate_first_rising_cell_and_sum3x3(const int *mat, int rows, int cols, int k, int *sum3x3, int *hit_r, int *hit_c)
{
    int r, c;
    int found_r = -1;
    int found_c = -1;

    if (!mat || !sum3x3 || rows <= 0 || cols <= 1) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        const int *row_ptr = mat + r * cols;
        for (c = 0; c < cols - 1; ++c) {
            if (row_ptr[c + 1] > k) {
                found_r = r;
                found_c = c + 1;
                break;
            }
        }
        if (found_r >= 0) {
            break;
        }
    }

    if (found_r < 0) {
        *sum3x3 = 0;
        if (hit_r) *hit_r = -1;
        if (hit_c) *hit_c = -1;
        return 0;
    }

    {
        int acc = 0;
        int r0 = found_r - 1;
        int r1 = found_r + 1;
        int c0 = found_c - 1;
        int c1 = found_c + 1;

        for (r = r0; r <= r1; ++r) {
            const int *nbr_row;
            if (r < 0 || r >= rows) {
                continue;
            }
            nbr_row = mat + r * cols;
            for (c = c0; c <= c1; ++c) {
                if (c < 0 || c >= cols) {
                    continue;
                }
                acc += nbr_row[c];
            }
        }

        *sum3x3 = acc;
    }

    if (hit_r) *hit_r = found_r;
    if (hit_c) *hit_c = found_c;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_first_rising_cell_and_sum3x3(const int *mat, int rows, int cols, int k, int *sum3x3, int *hit_r, int *hit_c)
{
    int r, c;
    int found_r = -1;
    int found_c = -1;

    if (!mat || !sum3x3 || rows <= 0 || cols <= 1) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        const int32_t *row_ptr = (const int32_t *)(mat + r * cols);
        int base_c = 0;
        const int limit = cols - 1;

        while (base_c < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - base_c));
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + base_c + 1, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, k, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                found_r = r;
                found_c = base_c + (int)first + 1;
                goto found_done;
            }
            base_c += (int)vl;
        }
    }

found_done:
    if (found_r < 0) {
        *sum3x3 = 0;
        if (hit_r) *hit_r = -1;
        if (hit_c) *hit_c = -1;
        return 0;
    }

    {
        int acc = 0;
        int r0 = found_r - 1;
        int r1 = found_r + 1;
        int c0 = found_c - 1;
        int c1 = found_c + 1;

        for (r = r0; r <= r1; ++r) {
            if (r < 0 || r >= rows) continue;
            const int *nbr_row = mat + r * cols;
            for (c = c0; c <= c1; ++c) {
                if (c < 0 || c >= cols) continue;
                acc += nbr_row[c];
            }
        }

        *sum3x3 = acc;
    }

    if (hit_r) *hit_r = found_r;
    if (hit_c) *hit_c = found_c;
    return 1;
}
