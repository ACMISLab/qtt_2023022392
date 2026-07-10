/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2614
 * Dataset record id: teacher::codenet_5f17db31e68d55e4_variant_b::grounded_direct_v1
 * sample_id: codenet_5f17db31e68d55e4_variant_b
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
void accumulate_reflected_neighbors(const int *src, int *dst, int rows, int cols, int radius)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int reflected_r = rows - r - 1;
        for (int c = 0; c < cols; ++c) {
            int reflected_c = cols - c - 1;
            long sum = 0;
            int count = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = reflected_r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_base = rr * cols;

                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = reflected_c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[row_base + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = (count > 0) ? (int)(sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_reflected_neighbors(const int *src, int *dst, int rows, int cols, int radius)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int r = 0; r < rows; ++r) {
        const int reflected_r = rows - r - 1;
        int rr_start = reflected_r - radius;
        int rr_end = reflected_r + radius;
        if (rr_start < 0) {
            rr_start = 0;
        }
        if (rr_end >= rows) {
            rr_end = rows - 1;
        }
        const int height = rr_end - rr_start + 1;

        for (int c = 0; c < cols; ++c) {
            const int reflected_c = cols - c - 1;
            int cc_start = reflected_c - radius;
            int cc_end = reflected_c + radius;
            if (cc_start < 0) {
                cc_start = 0;
            }
            if (cc_end >= cols) {
                cc_end = cols - 1;
            }
            const int width = cc_end - cc_start + 1;
            const int count = width * height;

            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            for (int rr = rr_start; rr <= rr_end; ++rr) {
                const int *row = src + (ptrdiff_t)rr * (ptrdiff_t)cols + (ptrdiff_t)cc_start;
                for (int x = 0; x < width; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - x));
                    vint32m1_t v32 = __riscv_vle32_v_i32m1(row + x, vl);
                    vint64m2_t w = __riscv_vwadd_vx_i64m2(v32, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
                    x += (int)vl;
                }
            }

            __riscv_vsetvl_e64m2(vlmax);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
            long sum = __riscv_vmv_x_s_i64m1_i64(red);
            dst[r * cols + c] = (count > 0) ? (int)(sum / count) : 0;
        }
    }
}
