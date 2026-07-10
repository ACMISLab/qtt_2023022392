/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6537
 * Dataset record id: teacher::codenet_1e22f2d60daa8371_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1e22f2d60daa8371_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int collect_balanced_pivots(const int *grid, int rows, int cols, long long *prefix, int *out_rc, int max_out) {
    if (grid == 0 || prefix == 0 || out_rc == 0 || rows <= 0 || cols <= 0 || max_out <= 0) {
        return 0;
    }

    int stride = cols + 1;
    for (int r = 0; r <= rows; ++r) {
        for (int c = 0; c <= cols; ++c) {
            prefix[r * stride + c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        long long row_acc = 0;
        for (int c = 0; c < cols; ++c) {
            row_acc += (long long)grid[r * cols + c];
            prefix[(r + 1) * stride + (c + 1)] = prefix[r * stride + (c + 1)] + row_acc;
        }
    }

    long long total = prefix[rows * stride + cols];
    long long half = total / 2;
    int found = 0;
    long long best_worst = 0;
    int best_r = 0;
    int best_c = 0;
    int has_best = 0;

    for (int r = 0; r < rows; ++r) {
        long long top = prefix[r * stride + cols];
        long long row_sum = prefix[(r + 1) * stride + cols] - prefix[r * stride + cols];
        long long bottom = total - prefix[(r + 1) * stride + cols];

        for (int c = 0; c < cols; ++c) {
            long long left = prefix[(r + 1) * stride + c] - prefix[r * stride + c];
            long long pivot = (long long)grid[r * cols + c];
            long long right = row_sum - left - pivot;

            long long worst = top;
            if (bottom > worst) worst = bottom;
            if (left > worst) worst = left;
            if (right > worst) worst = right;

            if (!has_best || worst < best_worst) {
                best_worst = worst;
                best_r = r;
                best_c = c;
                has_best = 1;
            }

            if (top <= half && bottom <= half && left <= half && right <= half) {
                if (found < max_out) {
                    out_rc[2 * found] = r;
                    out_rc[2 * found + 1] = c;
                }
                ++found;
            }
        }
    }

    if (found == 0 && has_best) {
        out_rc[0] = best_r;
        out_rc[1] = best_c;
        return 1;
    }

    return found < max_out ? found : max_out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_balanced_pivots(const int *grid, int rows, int cols, long long *prefix, int *out_rc, int max_out)
{
    if (grid == 0 || prefix == 0 || out_rc == 0 || rows <= 0 || cols <= 0 || max_out <= 0) {
        return 0;
    }

    int stride = cols + 1;
    for (int r = 0; r <= rows; ++r) {
        int c = 0;
        while (c < stride) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(stride - c));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(prefix + r * stride + c), vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        long long row_acc = 0;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const int *gptr = grid + (size_t)r * (size_t)cols + (size_t)c;
            const long long *tptr = prefix + (size_t)r * (size_t)stride + (size_t)c + 1;
            long long *dptr = prefix + (size_t)(r + 1) * (size_t)stride + (size_t)c + 1;

            vint32m1_t vg32 = __riscv_vle32_v_i32m1(gptr, vl);
            vint64m2_t v = __riscv_vwadd_vx_i64m2(vg32, 0, vl);

            vint64m2_t vsum = v;
            vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint64m2_t vshift = __riscv_vslideup_vx_i64m2(vzero, vsum, off, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, vshift, vl);
            }
            if (row_acc != 0) {
                vsum = __riscv_vadd_vx_i64m2(vsum, (int64_t)row_acc, vl);
            }

            vint64m2_t vtop = __riscv_vle64_v_i64m2((const int64_t *)tptr, vl);
            vint64m2_t vdst = __riscv_vadd_vv_i64m2(vtop, vsum, vl);
            __riscv_vse64_v_i64m2((int64_t *)dptr, vdst, vl);

            vint64m2_t vlast = __riscv_vslidedown_vx_i64m2(vsum, vl - 1, vl);
            row_acc = (long long)__riscv_vmv_x_s_i64m2_i64(vlast);

            c += (int)vl;
        }
    }

    long long total = prefix[rows * stride + cols];
    long long half = total / 2;
    int found = 0;
    long long best_worst = 0;
    int best_r = 0;
    int best_c = 0;
    int has_best = 0;

    for (int r = 0; r < rows; ++r) {
        long long top = prefix[r * stride + cols];
        long long row_sum = prefix[(r + 1) * stride + cols] - prefix[r * stride + cols];
        long long bottom = total - prefix[(r + 1) * stride + cols];

        for (int c = 0; c < cols; ++c) {
            long long left = prefix[(r + 1) * stride + c] - prefix[r * stride + c];
            long long pivot = (long long)grid[r * cols + c];
            long long right = row_sum - left - pivot;

            long long worst = top;
            if (bottom > worst) worst = bottom;
            if (left > worst) worst = left;
            if (right > worst) worst = right;

            if (!has_best || worst < best_worst) {
                best_worst = worst;
                best_r = r;
                best_c = c;
                has_best = 1;
            }

            if (top <= half && bottom <= half && left <= half && right <= half) {
                if (found < max_out) {
                    out_rc[2 * found] = r;
                    out_rc[2 * found + 1] = c;
                }
                ++found;
            }
        }
    }

    if (found == 0 && has_best) {
        out_rc[0] = best_r;
        out_rc[1] = best_c;
        return 1;
    }

    return found < max_out ? found : max_out;
}
