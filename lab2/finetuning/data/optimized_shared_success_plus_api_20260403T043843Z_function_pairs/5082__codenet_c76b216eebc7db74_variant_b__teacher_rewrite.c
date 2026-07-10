/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5082
 * Dataset record id: teacher::codenet_c76b216eebc7db74_variant_b::grounded_direct_v1
 * sample_id: codenet_c76b216eebc7db74_variant_b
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
void neighborhood_contrast_range(const int *src, int rows, int cols, int src_stride, int radius, int *dst, int dst_stride)
{
    int r, c;
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int minv = src[r * src_stride + c];
            int maxv = minv;
            int sum = 0;
            int cnt = 0;

            int rr, cc;
            for (rr = r0; rr <= r1; ++rr) {
                int base = rr * src_stride;
                for (cc = c0; cc <= c1; ++cc) {
                    int v = src[base + cc];
                    if (v < minv) minv = v;
                    if (v > maxv) maxv = v;
                    sum += v;
                    ++cnt;
                }
            }

            int range = maxv - minv + 1;
            int mean = sum / cnt;
            int center = src[r * src_stride + c];
            dst[r * dst_stride + c] = (center - mean) * 256 / range;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_contrast_range(const int *src, int rows, int cols, int src_stride, int radius, int *dst, int dst_stride)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
    vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);
    int red_buf[1];

    int r, c;
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int width = c1 - c0 + 1;
            int height = r1 - r0 + 1;
            int cnt = width * height;
            int center = src[r * src_stride + c];

            vint32m1_t vsum = vzero_max;
            vint32m1_t vminv = vmin_init;
            vint32m1_t vmaxv = vmax_init;

            int rr;
            for (rr = r0; rr <= r1; ++rr) {
                int base = rr * src_stride + c0;
                int cc = 0;
                int remaining = width;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    const int *row_ptr = src + base + cc;

                    vint32m1_t vvals = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vvals, vl);
                    vminv = __riscv_vmin_vv_i32m1(vminv, vvals, vl);
                    vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vvals, vl);

                    cc += (int)vl;
                    remaining -= (int)vl;
                }
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero_max, vlmax);
            __riscv_vse32_v_i32m1(red_buf, red, 1);
            int sum = red_buf[0];

            red = __riscv_vredmin_vs_i32m1_i32m1(vminv, vmin_init, vlmax);
            __riscv_vse32_v_i32m1(red_buf, red, 1);
            int minv = red_buf[0];

            red = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vmax_init, vlmax);
            __riscv_vse32_v_i32m1(red_buf, red, 1);
            int maxv = red_buf[0];

            int range = maxv - minv + 1;
            int mean = sum / cnt;
            dst[r * dst_stride + c] = (center - mean) * 256 / range;
        }
    }
}
