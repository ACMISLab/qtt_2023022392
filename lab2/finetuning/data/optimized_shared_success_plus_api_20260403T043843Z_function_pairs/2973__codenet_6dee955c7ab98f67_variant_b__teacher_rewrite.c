/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2973
 * Dataset record id: teacher::codenet_6dee955c7ab98f67_variant_b::grounded_direct_v1
 * sample_id: codenet_6dee955c7ab98f67_variant_b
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
long long select_peak_patch(const int *grid, int rows, int cols, int patch_h, int patch_w, int *peak_row, int *peak_col)
{
    if (!grid || rows <= 0 || cols <= 0 || patch_h <= 0 || patch_w <= 0 || patch_h > rows || patch_w > cols) {
        if (peak_row) *peak_row = -1;
        if (peak_col) *peak_col = -1;
        return 0;
    }

    long long best_score = 0;
    int have_best = 0;

    for (int r0 = 0; r0 <= rows - patch_h; ++r0) {
        for (int c0 = 0; c0 <= cols - patch_w; ++c0) {
            long long score = 0;

            for (int r = 0; r < patch_h; ++r) {
                int row_base = (r0 + r) * cols + c0;
                for (int c = 0; c < patch_w; ++c) {
                    int idx = row_base + c;
                    int v = grid[idx];

                    score += (long long)v * 4;
                    if (r > 0) score += grid[idx - cols];
                    if (r + 1 < patch_h) score += grid[idx + cols];
                    if (c > 0) score += grid[idx - 1];
                    if (c + 1 < patch_w) score += grid[idx + 1];
                }
            }

            if (!have_best || score > best_score) {
                have_best = 1;
                best_score = score;
                if (peak_row) *peak_row = r0;
                if (peak_col) *peak_col = c0;
            }
        }
    }

    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long select_peak_patch(const int *grid, int rows, int cols, int patch_h, int patch_w, int *peak_row, int *peak_col)
{
    if (!grid || rows <= 0 || cols <= 0 || patch_h <= 0 || patch_w <= 0 || patch_h > rows || patch_w > cols) {
        if (peak_row) *peak_row = -1;
        if (peak_col) *peak_col = -1;
        return 0;
    }

    long long best_score = 0;
    int have_best = 0;

    for (int r0 = 0; r0 <= rows - patch_h; ++r0) {
        for (int c0 = 0; c0 <= cols - patch_w; ++c0) {
            long long score = 0;

            size_t vlmax = 0;
            vint64m2_t vacc;
            if (patch_w > 2) {
                vlmax = __riscv_vsetvl_e32m1((size_t)(patch_w - 2));
                vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            }

            for (int r = 0; r < patch_h; ++r) {
                const int *row = grid + (r0 + r) * cols + c0;

                int vert = 2;
                if (r == 0) vert -= 1;
                if (r + 1 == patch_h) vert -= 1;
                int base_w = 4 + vert;

                if (patch_w == 1) {
                    score += (long long)row[0] * (long long)base_w;
                    continue;
                }

                int edge_w = base_w + 1;
                score += (long long)row[0] * (long long)edge_w;
                score += (long long)row[patch_w - 1] * (long long)edge_w;

                if (patch_w > 2) {
                    int mid_w = base_w + 2;
                    int c = 0;
                    while (c < patch_w - 2) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(patch_w - 2 - c));
                        vint32m1_t v32 = __riscv_vle32_v_i32m1(row + 1 + c, vl);
                        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
                        vint64m2_t vprod = __riscv_vmul_vx_i64m2(v64, (long)mid_w, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                        c += (int)vl;
                    }
                }
            }

            if (patch_w > 2) {
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                int64_t lane0[1];
                __riscv_vse64_v_i64m1(lane0, vred, 1);
                score += (long long)lane0[0];
            }

            if (!have_best || score > best_score) {
                have_best = 1;
                best_score = score;
                if (peak_row) *peak_row = r0;
                if (peak_col) *peak_col = c0;
            }
        }
    }

    return best_score;
}
