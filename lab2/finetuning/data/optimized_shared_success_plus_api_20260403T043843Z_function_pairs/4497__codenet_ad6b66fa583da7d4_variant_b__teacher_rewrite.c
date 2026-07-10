/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4497
 * Dataset record id: teacher::codenet_ad6b66fa583da7d4_variant_b::grounded_direct_v1
 * sample_id: codenet_ad6b66fa583da7d4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int accumulate_ordered_rows_prefix(const int *matrix, int rows, int cols, int *prefix_out) {
    if (!matrix || !prefix_out || rows <= 0 || cols <= 0) {
        return -1;
    }

    int accepted_rows = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        int len = 0;

        while (len < cols && row[len] != 0) {
            ++len;
        }

        int ordered = 1;
        for (int c = 1; c < len; ++c) {
            if (row[c - 1] > row[c]) {
                ordered = 0;
                break;
            }
        }

        for (int c = 0; c < cols; ++c) {
            int value = (ordered && c < len) ? row[c] : 0;
            int up = (r > 0) ? prefix_out[(r - 1) * cols + c] : 0;
            int left = (c > 0) ? prefix_out[r * cols + (c - 1)] : 0;
            int diag = (r > 0 && c > 0) ? prefix_out[(r - 1) * cols + (c - 1)] : 0;
            prefix_out[r * cols + c] = value + up + left - diag;
        }

        if (ordered) {
            ++accepted_rows;
        }
    }

    return accepted_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_ordered_rows_prefix(const int *matrix, int rows, int cols, int *prefix_out)
{
    if (!matrix || !prefix_out || rows <= 0 || cols <= 0) {
        return -1;
    }

    int accepted_rows = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        int *cur_row = prefix_out + r * cols;
        const int *up_row = (r > 0) ? (prefix_out + (r - 1) * cols) : (const int *)0;

        int len = 0;
        while (len < cols && row[len] != 0) {
            ++len;
        }

        int ordered = 1;
        for (int c = 1; c < len; ++c) {
            if (row[c - 1] > row[c]) {
                ordered = 0;
                break;
            }
        }

        int active = ordered ? len : 0;
        int running = 0;
        int prev_up = 0;

        int c = 0;

        while (c < active) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(active - c));

            vint32m1_t vval = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);

            vint32m1_t vbase = vval;
            if (up_row) {
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up_row + c), vl);
                vint32m1_t vfill = __riscv_vmv_v_x_i32m1(prev_up, vl);
                vint32m1_t vup_prev = __riscv_vslideup_vx_i32m1(vfill, vup, 1, vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vup, vup_prev, vl);
                vbase = __riscv_vadd_vv_i32m1(vval, vdiff, vl);
            }

            vint32m1_t vscan = vbase;
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, offset, vl);
                vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
            }

            vscan = __riscv_vadd_vx_i32m1(vscan, running, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cur_row + c), vscan, vl);

            c += (int)vl;
            running = cur_row[c - 1];
            if (up_row) {
                prev_up = up_row[c - 1];
            }
        }

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vbase;
            if (up_row) {
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up_row + c), vl);
                vint32m1_t vfill = __riscv_vmv_v_x_i32m1(prev_up, vl);
                vint32m1_t vup_prev = __riscv_vslideup_vx_i32m1(vfill, vup, 1, vl);
                vbase = __riscv_vsub_vv_i32m1(vup, vup_prev, vl);
            } else {
                vbase = __riscv_vmv_v_x_i32m1(0, vl);
            }

            vint32m1_t vscan = vbase;
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, offset, vl);
                vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
            }

            vscan = __riscv_vadd_vx_i32m1(vscan, running, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cur_row + c), vscan, vl);

            c += (int)vl;
            running = cur_row[c - 1];
            if (up_row) {
                prev_up = up_row[c - 1];
            }
        }

        if (ordered) {
            ++accepted_rows;
        }
    }

    return accepted_rows;
}
