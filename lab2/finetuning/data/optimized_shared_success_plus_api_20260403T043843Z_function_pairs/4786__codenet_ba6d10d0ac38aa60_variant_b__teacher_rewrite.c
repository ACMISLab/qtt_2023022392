/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4786
 * Dataset record id: teacher::codenet_ba6d10d0ac38aa60_variant_b::grounded_direct_v1
 * sample_id: codenet_ba6d10d0ac38aa60_variant_b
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
void digit_radius_neighborhood_filter(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long x = src[r][c];
            if (x < 0) {
                x = -x;
            }

            int count = 0;
            while (x) {
                x /= 10;
                count++;
            }
            if (count == 0) {
                count = 1;
            }

            int radius = (count % 2) + 1;
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long long sum = 0;
            int n = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    sum += src[rr][cc];
                    n++;
                    cc++;
                }
                rr++;
            }

            dst[r][c] = (int)(sum / n);
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_radius_neighborhood_filter(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vl1);
    int64_t tmp[1];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long x = (long long)src[r][c];
            if (x < 0) {
                x = -x;
            }

            int count = 0;
            while (x) {
                x /= 10;
                count++;
            }
            if (count == 0) {
                count = 1;
            }

            int radius = 1 + (count & 1);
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
            int n = width * height;

            long long sum = 0;
            int processed = 0;
            while (processed < width) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(width - processed));
                vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    const int32_t *base = (const int32_t *)&src[rr][c0 + processed];
                    vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                    acc = __riscv_vadd_vv_i64m2(acc, v64, vl);
                }

                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(acc, vacc0, vl);
                __riscv_vse64_v_i64m1(tmp, vsum, vl1);
                sum += (long long)tmp[0];

                processed += (int)vl;
            }

            dst[r][c] = (int)(sum / n);
        }
    }
}
