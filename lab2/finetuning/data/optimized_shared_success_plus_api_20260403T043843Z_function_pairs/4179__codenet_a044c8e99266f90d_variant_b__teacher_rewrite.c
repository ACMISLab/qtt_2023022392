/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4179
 * Dataset record id: teacher::codenet_a044c8e99266f90d_variant_b::grounded_direct_v1
 * sample_id: codenet_a044c8e99266f90d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int build_lower_tri_stencil(const int *matrix, int n, int ld, int *tri_values, int *row_lengths)
{
    int base = 0;
    for (int i = 0; i < n; ++i) {
        row_lengths[i] = i + 1;
        for (int j = 0; j <= i; ++j) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < n) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < n) ? (j + 1) : j;
            int sum = 0;

            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = matrix + r * ld;
                for (int c = c0; c <= c1; ++c) {
                    sum += row_ptr[c];
                }
            }

            if (i == 0 && j == 0) {
                tri_values[0] = sum + 1;
            } else {
                int carry = 0;
                if (i > 0 && j < i) {
                    int prev_row_base = base - i;
                    carry = tri_values[prev_row_base + j] / 2;
                }
                tri_values[base + j] = sum + carry;
            }
        }
        base += i + 1;
    }
    return base;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_lower_tri_stencil(const int *matrix, int n, int ld, int *tri_values, int *row_lengths)
{
    int base = 0;
    for (int i = 0; i < n; ++i) {
        row_lengths[i] = i + 1;

        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < n) ? (i + 1) : i;

        {
            int j = 0;
            int c0 = 0;
            int c1 = (j + 1 < n) ? (j + 1) : j;
            int sum = 0;
            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = matrix + r * ld;
                for (int c = c0; c <= c1; ++c) {
                    sum += row_ptr[c];
                }
            }
            if (i == 0) {
                tri_values[0] = sum + 1;
            } else {
                int prev_row_base = base - i;
                int carry = tri_values[prev_row_base] / 2;
                tri_values[base] = sum + carry;
            }
        }

        int interior_end = i - 1;
        for (int j = 1; j <= interior_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j + 1));
            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = matrix + r * ld;
                vint32m1_t v_l = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (j - 1)), vl);
                vint32m1_t v_m = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);
                vint32m1_t v_r = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + (j + 1)), vl);
                vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
            }

            int prev_row_base = base - i;
            vint32m1_t v_prev = __riscv_vle32_v_i32m1((const int32_t *)(tri_values + prev_row_base + j), vl);
            vint32m1_t v_carry = __riscv_vdiv_vx_i32m1(v_prev, 2, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_carry, vl);
            __riscv_vse32_v_i32m1((int32_t *)(tri_values + base + j), v_sum, vl);

            j += (int)vl;
        }

        if (i > 0) {
            int j = i;
            int c0 = j - 1;
            int c1 = (j + 1 < n) ? (j + 1) : j;
            int sum = 0;
            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = matrix + r * ld;
                for (int c = c0; c <= c1; ++c) {
                    sum += row_ptr[c];
                }
            }
            tri_values[base + j] = sum;
        }

        base += i + 1;
    }
    return base;
}
