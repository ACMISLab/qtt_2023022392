/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5341
 * Dataset record id: teacher::codenet_d44f59819c4695af_variant_a::grounded_direct_v1
 * sample_id: codenet_d44f59819c4695af_variant_a
 * split: train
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
int fuse_row_col_signal(const int *grid, int rows, int cols, int stride,
                        int *row_signal, int *col_signal, int threshold) {
    if (!grid || !row_signal || !col_signal || rows <= 0 || cols <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < rows; ++i) {
        row_signal[i] = 0;
    }
    for (int j = 0; j < cols; ++j) {
        col_signal[j] = 0;
    }

    int total = 0;
    for (int i = 0; i < rows; ++i) {
        int row_hits = 0;
        int row_sum = 0;
        int base = i * cols;

        for (int j = 0; j < cols; j += stride) {
            int v = grid[base + j];
            if (v >= threshold) {
                row_hits += 1;
                row_sum += v;
                col_signal[j] += 2;
            } else if (v > 0) {
                row_sum += v;
                col_signal[j] += 1;
            } else if (v < 0) {
                row_sum -= (-v + 1) / 2;
                if (col_signal[j] > 0) {
                    col_signal[j] -= 1;
                }
            }
        }

        row_signal[i] = (row_hits > 0) ? (row_sum + row_hits) : (row_sum - threshold);
        total += row_signal[i];
    }

    for (int j = 0; j < cols; ++j) {
        total += col_signal[j];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_row_col_signal(const int *grid, int rows, int cols, int stride, int *row_signal, int *col_signal, int threshold)
{
    if (!grid || !row_signal || !col_signal || rows <= 0 || cols <= 0 || stride <= 0) {
        return -1;
    }

    memset(row_signal, 0, (size_t)rows * sizeof(int));
    memset(col_signal, 0, (size_t)cols * sizeof(int));

    const int count = ((cols - 1) / stride) + 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int total = 0;

    for (int i = 0; i < rows; ++i) {
        int row_hits = 0;
        int row_sum = 0;
        const int *row_ptr = grid + i * cols;

        for (int k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t vgrid = __riscv_vlse32_v_i32m1(row_ptr + k * stride, byte_stride, vl);
            vint32m1_t vcol = __riscv_vlse32_v_i32m1(col_signal + k * stride, byte_stride, vl);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vgrid, threshold, vl);
            vbool32_t m_gt0 = __riscv_vmsgt_vx_i32m1_b32(vgrid, 0, vl);
            vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vgrid, 0, vl);
            vbool32_t m_not_ge = __riscv_vmnot_m_b32(m_ge, vl);
            vbool32_t m_pos = __riscv_vmand_mm_b32(m_gt0, m_not_ge, vl);
            vbool32_t m_neg = __riscv_vmand_mm_b32(m_lt0, m_not_ge, vl);

            row_hits += (int)__riscv_vcpop_m_b32(m_ge, vl);

            vbool32_t m_sum_v = __riscv_vmor_mm_b32(m_ge, m_gt0, vl);
            vbool32_t m_inactive_sum = __riscv_vmnot_m_b32(m_sum_v, vl);
            vint32m1_t v_sum_vals = __riscv_vmerge_vxm_i32m1(vgrid, 0, m_inactive_sum, vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_sum_vals, v_zero, vl);
            int32_t sum_pos = 0;
            __riscv_vse32_v_i32m1(&sum_pos, v_sum, 1);
            row_sum += (int)sum_pos;

            vbool32_t m_inactive_neg = __riscv_vmnot_m_b32(m_neg, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vgrid, vl);
            vneg = __riscv_vadd_vx_i32m1(vneg, 1, vl);
            vint32m1_t vterm = __riscv_vsra_vx_i32m1(vneg, 1, vl);
            vint32m1_t v_neg_vals = __riscv_vmerge_vxm_i32m1(vterm, 0, m_inactive_neg, vl);
            vint32m1_t v_sum_neg = __riscv_vredsum_vs_i32m1_i32m1(v_neg_vals, v_zero, vl);
            int32_t sum_neg = 0;
            __riscv_vse32_v_i32m1(&sum_neg, v_sum_neg, 1);
            row_sum -= (int)sum_neg;

            vint32m1_t vinc = __riscv_vmv_v_x_i32m1(0, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vinc, 2, m_ge, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vinc, 1, m_pos, vl);
            vcol = __riscv_vadd_vv_i32m1(vcol, vinc, vl);

            vbool32_t m_col_gt0 = __riscv_vmsgt_vx_i32m1_b32(vcol, 0, vl);
            vbool32_t m_dec = __riscv_vmand_mm_b32(m_neg, m_col_gt0, vl);
            vint32m1_t vdec = __riscv_vmerge_vxm_i32m1(v_zero, 1, m_dec, vl);
            vcol = __riscv_vsub_vv_i32m1(vcol, vdec, vl);

            __riscv_vsse32_v_i32m1(col_signal + k * stride, byte_stride, vcol, vl);
            k += (int)vl;
        }

        row_signal[i] = (row_hits > 0) ? (row_sum + row_hits) : (row_sum - threshold);
        total += row_signal[i];
    }

    for (int j = 0; j < cols; ++j) {
        total += col_signal[j];
    }

    return total;
}
