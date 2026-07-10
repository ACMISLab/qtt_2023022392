/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7097
 * Dataset record id: teacher::codenet_cc417df3b5c00fd7_variant_a::grounded_direct_v1
 * sample_id: codenet_cc417df3b5c00fd7_variant_a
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
long long reduce_strided_margin(const int *grid, int rows, int cols, int row_stride, const int *row_caps, const int *col_caps, int col_step, int bias) {
    if (!grid || !row_caps || !col_caps || rows <= 0 || cols <= 0 || row_stride < cols || col_step <= 0) {
        return 0;
    }

    long long total = 0;
    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + i * row_stride;
        int row_cap = row_caps[i];
        for (int j = 0; j < cols; j += col_step) {
            int v = row_ptr[j];
            int room_row = row_cap - v;
            int room_col = col_caps[j] - v;
            int usable = (room_row < room_col) ? room_row : room_col;

            if (usable > bias) {
                total += (long long)(usable - bias);
            } else if (((i + j) & 1) == 0) {
                total -= (long long)(bias - usable);
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_margin(const int *grid, int rows, int cols, int row_stride, const int *row_caps, const int *col_caps, int col_step, int bias)
{
    if (!grid || !row_caps || !col_caps || rows <= 0 || cols <= 0 || row_stride < cols || col_step <= 0) {
        return 0;
    }

    long long total = 0;

    if (col_step == 1) {
        for (int i = 0; i < rows; ++i) {
            const int *row_ptr = grid + i * row_stride;
            int row_cap = row_caps[i];
            size_t vlmax = __riscv_vsetvl_e64m2((size_t)cols);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            int j = 0;
            while (j < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

                vint32m1_t v_vals = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);
                vint32m1_t v_col_caps = __riscv_vle32_v_i32m1((const int32_t *)(col_caps + j), vl);

                vint32m1_t v_neg_vals = __riscv_vmul_vx_i32m1(v_vals, -1, vl);
                vint32m1_t v_room_row = __riscv_vadd_vx_i32m1(v_neg_vals, row_cap, vl);
                vint32m1_t v_room_col = __riscv_vadd_vv_i32m1(v_col_caps, v_neg_vals, vl);
                vint32m1_t v_usable = __riscv_vmin_vv_i32m1(v_room_row, v_room_col, vl);
                vint32m1_t v_delta = __riscv_vadd_vx_i32m1(v_usable, -bias, vl);

                vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_delta, 0, vl);

                unsigned int base_par = (unsigned int)((i + j) & 1);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
                vbool32_t m_even = base_par ? __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vl)
                                            : __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
                vbool32_t m_add = __riscv_vmor_mm_b32(m_pos, m_even, vl);

                vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(v_zero, v_delta, m_add, vl);
                vint64m2_t v_contrib64 = __riscv_vwadd_vx_i64m2(v_contrib, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v_contrib64, vl);

                j += (int)vl;
            }

            vint64m1_t v_zero64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero64, vlmax);
            int64_t lane0[1];
            __riscv_vse64_v_i64m1(lane0, v_sum, 1);
            total += (long long)lane0[0];
        }

        return total;
    }

    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + i * row_stride;
        int row_cap = row_caps[i];
        for (int j = 0; j < cols; j += col_step) {
            int v = row_ptr[j];
            int room_row = row_cap - v;
            int room_col = col_caps[j] - v;
            int usable = (room_row < room_col) ? room_row : room_col;

            if (usable > bias) {
                total += (long long)(usable - bias);
            } else if (((i + j) & 1) == 0) {
                total -= (long long)(bias - usable);
            }
        }
    }

    return total;
}
