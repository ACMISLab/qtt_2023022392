/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5041
 * Dataset record id: teacher::codenet_c57868f345df7942_variant_b::grounded_direct_v1
 * sample_id: codenet_c57868f345df7942_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int max_neighborhood_sum_3x3(const int *grid, int rows, int cols, int stride) {
    if (grid == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        int best = grid[0];
        for (int r = 0; r < rows; ++r) {
            const int *row = grid + r * stride;
            for (int c = 0; c < cols; ++c) {
                if (row[c] > best) {
                    best = row[c];
                }
            }
        }
        return best;
    }

    int best_sum = 0;
    int initialized = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *p = grid + (r + dr) * stride + (c - 1);
                sum += p[0] + p[1] + p[2];
            }
            if (!initialized || sum > best_sum) {
                best_sum = sum;
                initialized = 1;
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_neighborhood_sum_3x3(const int *grid, int rows, int cols, int stride)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    const int int_min = (-2147483647 - 1);

    if (rows < 3 || cols < 3) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(int_min, vlmax);

        for (int r = 0; r < rows; ++r) {
            const int *row = grid + r * stride;
            size_t off = 0;
            while (off < (size_t)cols) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)cols - off);
                const vint32m1_t v = __riscv_vle32_v_i32m1(row + off, vl);
                vmaxv = __riscv_vmax_vv_i32m1(vmaxv, v, vl);
                off += vl;
            }
        }

        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(int_min, vlmax);
        const vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
        return __riscv_vmv_x_s_i32m1_i32(vred);
    }

    const int inner_cols = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(int_min, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_top = grid + (r - 1) * stride;
        const int *row_mid = grid + r * stride;
        const int *row_bot = grid + (r + 1) * stride;

        for (int i = 0; i < inner_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - i));
            int c = i + 1;

            vint32m1_t t0 = __riscv_vle32_v_i32m1(row_top + (c - 1), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(row_top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(row_top + (c + 1), vl);
            vint32m1_t top_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(t0, t1, vl), t2, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(row_mid + (c - 1), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(row_mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(row_mid + (c + 1), vl);
            vint32m1_t mid_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(m0, m1, vl), m2, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_bot + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_bot + (c + 1), vl);
            vint32m1_t bot_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b0, b1, vl), b2, vl);

            vint32m1_t sum_vec = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_sum, mid_sum, vl), bot_sum, vl);

            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, sum_vec, vl);

            i += (int)vl;
        }
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(int_min, vlmax);
    const vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
