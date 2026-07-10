/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0415
 * Dataset record id: teacher::codenet_093722f446a1f424_variant_a::grounded_direct_v1
 * sample_id: codenet_093722f446a1f424_variant_a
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
int accumulate_strided_hotspots(const int *matrix, int rows, int cols, int row_stride, int step, int threshold, int *row_peak, int *col_peak) {
    if (!matrix || !row_peak || !col_peak || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    for (int r = 0; r < rows; ++r) {
        row_peak[r] = matrix[r * row_stride];
    }
    for (int c = 0; c < cols; ++c) {
        col_peak[c] = matrix[c];
    }

    int score = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * row_stride;
        int row_gain = 0;

        for (int c = 0; c < cols; c += step) {
            int v = row_ptr[c];

            if (v > row_peak[r]) {
                row_peak[r] = v;
            }
            if (v > col_peak[c]) {
                col_peak[c] = v;
            }

            if (v >= threshold) {
                row_gain += v - threshold;
            } else if ((c & 1) == 0) {
                row_gain -= (threshold - v) / 2;
            }
        }

        if (row_gain > 0) {
            score += row_gain;
        }
    }

    for (int c = 0; c < cols; c += step) {
        if (col_peak[c] > threshold) {
            score += col_peak[c] - threshold;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_hotspots(const int *matrix,
                               int rows,
                               int cols,
                               int row_stride,
                               int step,
                               int threshold,
                               int *row_peak,
                               int *col_peak)
{
    if (!matrix || !row_peak || !col_peak || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    for (int r = 0; r < rows; ++r) {
        row_peak[r] = matrix[r * row_stride];
    }
    for (int c = 0; c < cols; ++c) {
        col_peak[c] = matrix[c];
    }

    ptrdiff_t byte_step = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    int lane_total = (cols - 1) / step + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)lane_total);
    int score = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)row_stride;

        vint32m1_t vmaxacc = __riscv_vmv_v_x_i32m1(row_ptr[0], vlmax);
        vint32m1_t vgain = __riscv_vmv_v_x_i32m1(0, vlmax);

        int c = 0;
        int idx = 0;
        while (idx < lane_total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_total - idx));

            vint32m1_t vvals = __riscv_vlse32_v_i32m1(row_ptr + c, byte_step, vl);

            vmaxacc = __riscv_vmax_vv_i32m1(vmaxacc, vvals, vl);

            vint32m1_t vcolp = __riscv_vlse32_v_i32m1(col_peak + c, byte_step, vl);
            vcolp = __riscv_vmax_vv_i32m1(vcolp, vvals, vl);
            __riscv_vsse32_v_i32m1(col_peak + c, byte_step, vcolp, vl);

            vint32m1_t x = __riscv_vsub_vx_i32m1(vvals, threshold, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t hi = __riscv_vmax_vv_i32m1(x, vzero, vl);
            vgain = __riscv_vadd_vv_i32m1(vgain, hi, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(x, 0, vl);
            if ((step & 1) == 0) {
                vint32m1_t half = __riscv_vsra_vx_i32m1(x, 1, vl);
                vint32m1_t xand1 = __riscv_vand_vx_i32m1(x, 1, vl);
                vbool32_t modd = __riscv_vmseq_vx_i32m1_b32(xand1, 1, vl);
                vbool32_t mcorr = __riscv_vmand_mm_b32(mneg, modd, vl);
                half = __riscv_vadd_vx_i32m1_m(mcorr, half, 1, vl);
                vgain = __riscv_vadd_vv_i32m1_m(mneg, vgain, half, vl);
            } else {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vid1 = __riscv_vand_vx_u32m1(vid, 1, vl);
                vbool32_t mlane_even = __riscv_vmseq_vx_u32m1_b32(vid1, 0, vl);
                vbool32_t mlane_odd = __riscv_vmseq_vx_u32m1_b32(vid1, 1, vl);
                vbool32_t meven = ((c & 1) == 0) ? mlane_even : mlane_odd;

                vbool32_t mlow = __riscv_vmand_mm_b32(mneg, meven, vl);
                vint32m1_t half = __riscv_vsra_vx_i32m1(x, 1, vl);
                vint32m1_t xand1 = __riscv_vand_vx_i32m1(x, 1, vl);
                vbool32_t modd = __riscv_vmseq_vx_i32m1_b32(xand1, 1, vl);
                vbool32_t mcorr = __riscv_vmand_mm_b32(mneg, modd, vl);
                half = __riscv_vadd_vx_i32m1_m(mcorr, half, 1, vl);

                vgain = __riscv_vadd_vv_i32m1_m(mlow, vgain, half, vl);
            }

            idx += (int)vl;
            c += (int)vl * step;
        }

        int max_buf[vlmax];
        int gain_buf[vlmax];
        __riscv_vse32_v_i32m1(max_buf, vmaxacc, vlmax);
        __riscv_vse32_v_i32m1(gain_buf, vgain, vlmax);

        int row_max = max_buf[0];
        int row_gain = 0;
        for (size_t j = 0; j < vlmax; ++j) {
            if (max_buf[j] > row_max) {
                row_max = max_buf[j];
            }
            row_gain += gain_buf[j];
        }

        row_peak[r] = row_max;
        if (row_gain > 0) {
            score += row_gain;
        }
    }

    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vlmax);
    int c = 0;
    int idx = 0;
    while (idx < lane_total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_total - idx));

        vint32m1_t vcolp = __riscv_vlse32_v_i32m1(col_peak + c, byte_step, vl);
        vint32m1_t x = __riscv_vsub_vx_i32m1(vcolp, threshold, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t add = __riscv_vmax_vv_i32m1(x, vzero, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, add, vl);

        idx += (int)vl;
        c += (int)vl * step;
    }

    int score_buf[vlmax];
    __riscv_vse32_v_i32m1(score_buf, vscore, vlmax);
    for (size_t j = 0; j < vlmax; ++j) {
        score += score_buf[j];
    }

    return score;
}
