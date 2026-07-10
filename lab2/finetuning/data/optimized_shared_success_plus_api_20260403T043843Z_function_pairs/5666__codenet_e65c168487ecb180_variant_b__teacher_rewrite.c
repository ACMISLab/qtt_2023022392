/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5666
 * Dataset record id: teacher::codenet_e65c168487ecb180_variant_b::grounded_direct_v1
 * sample_id: codenet_e65c168487ecb180_variant_b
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
int max_laplacian_streak(const int *grid, int rows, int cols)
{
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    int best = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row_above = grid + (r - 1) * cols;
        const int *row = grid + r * cols;
        const int *row_below = grid + (r + 1) * cols;
        int run = 0;

        for (int c = 1; c < cols - 1; ++c) {
            int lap = row_above[c] + row_below[c] + row[c - 1] + row[c + 1] - 4 * row[c];
            run += lap;
            if (run < 0) {
                run = 0;
            }
            if (run > best) {
                best = run;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_laplacian_streak(const int *grid, int rows, int cols)
{
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    int best = 0;
    const int inner_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row_above = (const int32_t *)(grid + (r - 1) * cols);
        const int32_t *row = (const int32_t *)(grid + r * cols);
        const int32_t *row_below = (const int32_t *)(grid + (r + 1) * cols);

        int32_t pref = 0;
        int32_t min_pref = 0;
        int32_t best_row = 0;

        int idx = 0;
        int c = 1;
        while (idx < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - idx));

            vint32m1_t v_above = __riscv_vle32_v_i32m1(row_above + c, vl);
            vint32m1_t v_below = __riscv_vle32_v_i32m1(row_below + c, vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1(row + (c - 1), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1(row + (c + 1), vl);
            vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_above, v_below, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

            vint32m1_t v_lap =
                __riscv_vadd_vv_i32m1(v_sum, __riscv_vmul_vx_i32m1(v_center, -4, vl), vl);

            vint32m1_t vsum = v_lap;
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vzero, vsum, shift, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vshifted, vl);
            }

            vint32m1_t vp = __riscv_vadd_vx_i32m1(vsum, pref, vl);

            vint32m1_t vmin = vp;
            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vmin, vmin, shift, vl);
                vmin = __riscv_vmin_vv_i32m1(vmin, vshifted, vl);
            }

            vint32m1_t vmin_pref = __riscv_vmv_v_x_i32m1(min_pref, vl);
            vint32m1_t vmin_excl = __riscv_vslideup_vx_i32m1(vmin_pref, vmin, 1, vl);
            vmin_excl = __riscv_vmin_vx_i32m1(vmin_excl, min_pref, vl);

            vint32m1_t vcand = __riscv_vsub_vv_i32m1(vp, vmin_excl, vl);
            vcand = __riscv_vmax_vx_i32m1(vcand, 0, vl);

            vint32m1_t vmaxv = vcand;
            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vmaxv, vmaxv, shift, vl);
                vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vshifted, vl);
            }

            int32_t pref_end =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vp, vl - 1, vl));
            int32_t min_end =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vmin, vl - 1, vl));
            int32_t best_chunk =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vmaxv, vl - 1, vl));

            if (best_chunk > best_row) {
                best_row = best_chunk;
            }
            pref = pref_end;
            if (min_end < min_pref) {
                min_pref = min_end;
            }

            idx += (int)vl;
            c += (int)vl;
        }

        if (best_row > best) {
            best = (int)best_row;
        }
    }

    return best;
}
