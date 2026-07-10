/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1282
 * Dataset record id: teacher::codenet_2dac92c8353c899e_variant_b::grounded_direct_v1
 * sample_id: codenet_2dac92c8353c899e_variant_b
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
long long tiled_neighborhood_accumulate(const int *src, int rows, int cols, int stride, int tile_h, int tile_w, int step_h, int step_w)
{
    if (!src || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }
    if (step_h <= 0) step_h = tile_h;
    if (step_w <= 0) step_w = tile_w;
    if (tile_h > rows || tile_w > cols) {
        return 0;
    }

    long long total = 0;

    for (int r0 = 0; r0 + tile_h <= rows; r0 += step_h) {
        for (int c0 = 0; c0 + tile_w <= cols; c0 += step_w) {
            long long tile_sum = 0;

            for (int r = 0; r < tile_h; ++r) {
                int rr = r0 + r;
                const int *row = src + rr * stride + c0;
                const int *row_up = (rr > 0) ? (src + (rr - 1) * stride + c0) : row;

                for (int c = 0; c < tile_w; ++c) {
                    int cur = row[c];
                    int left = (c > 0) ? row[c - 1] : cur;
                    int up = row_up[c];
                    tile_sum += (long long)(cur * 3 - left + up);
                }
            }

            total += tile_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long tiled_neighborhood_accumulate(const int *src, int rows, int cols, int stride, int tile_h, int tile_w, int step_h, int step_w)
{
    if (!src || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }
    if (step_h <= 0) {
        step_h = tile_h;
    }
    if (step_w <= 0) {
        step_w = tile_w;
    }
    if (tile_h > rows || tile_w > cols) {
        return 0;
    }

    long long total = 0;

    for (int r0 = 0; r0 + tile_h <= rows; r0 += step_h) {
        for (int c0 = 0; c0 + tile_w <= cols; c0 += step_w) {
            long long scalar_sum = 0;
            size_t vlmax = 0;
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
            if (tile_w > 1) {
                vlmax = __riscv_vsetvl_e32mf2((size_t)(tile_w - 1));
                vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
            }

            for (int r = 0; r < tile_h; ++r) {
                int rr = r0 + r;
                const int *row = src + rr * stride + c0;
                const int *row_up = (rr > 0) ? (src + (rr - 1) * stride + c0) : row;

                {
                    int cur0 = row[0];
                    int up0 = row_up[0];
                    scalar_sum += (long long)cur0 * 2 + (long long)up0;
                }

                if (tile_w > 1) {
                    const int32_t *curp = (const int32_t *)(row + 1);
                    const int32_t *leftp = (const int32_t *)(row + 0);
                    const int32_t *upp = (const int32_t *)(row_up + 1);
                    size_t remaining = (size_t)(tile_w - 1);
                    while (remaining) {
                        size_t vl = __riscv_vsetvl_e32mf2(remaining);
                        vint32mf2_t vcur = __riscv_vle32_v_i32mf2(curp, vl);
                        vint32mf2_t vleft = __riscv_vle32_v_i32mf2(leftp, vl);
                        vint32mf2_t vup = __riscv_vle32_v_i32mf2(upp, vl);

                        vacc = __riscv_vwmacc_vx_i64m1(vacc, 3, vcur, vl);
                        vacc = __riscv_vwmacc_vx_i64m1(vacc, 1, vup, vl);
                        vacc = __riscv_vwmacc_vx_i64m1(vacc, -1, vleft, vl);

                        curp += vl;
                        leftp += vl;
                        upp += vl;
                        remaining -= vl;
                    }
                }
            }

            long long tile_sum = scalar_sum;
            if (tile_w > 1) {
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
                int64_t sum_buf[1];
                __riscv_vse64_v_i64m1(sum_buf, vred, 1);
                tile_sum += (long long)sum_buf[0];
            }

            total += tile_sum;
        }
    }

    return total;
}
