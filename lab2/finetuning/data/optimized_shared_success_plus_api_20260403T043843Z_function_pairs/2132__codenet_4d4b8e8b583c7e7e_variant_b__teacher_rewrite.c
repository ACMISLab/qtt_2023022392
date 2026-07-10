/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2132
 * Dataset record id: teacher::codenet_4d4b8e8b583c7e7e_variant_b::grounded_direct_v1
 * sample_id: codenet_4d4b8e8b583c7e7e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void midband_box_blur(const float *src, float *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        int base = r * stride;
        while (c < cols) {
            dst[base + c] = src[base + c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 1 < rows) {
        fast += 2;
        slow += 1;
    }

    int radius = rows / 6;
    if (radius < 1) {
        radius = 1;
    }

    int band_begin = slow - radius;
    int band_end = slow + radius;

    if (band_begin < 1) {
        band_begin = 1;
    }
    if (band_end > rows - 2) {
        band_end = rows - 2;
    }

    r = band_begin;
    while (r <= band_end) {
        int up = (r - 1) * stride;
        int mid = r * stride;
        int down = (r + 1) * stride;

        int c_block = 1;
        while (c_block < cols - 1) {
            int c_limit = c_block + 4;
            if (c_limit > cols - 1) {
                c_limit = cols - 1;
            }

            int c = c_block;
            while (c < c_limit) {
                float sum =
                    src[up + c - 1] + src[up + c] + src[up + c + 1] +
                    src[mid + c - 1] + src[mid + c] + src[mid + c + 1] +
                    src[down + c - 1] + src[down + c] + src[down + c + 1];

                dst[mid + c] = sum * (1.0f / 9.0f);
                c++;
            }

            c_block += 4;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void midband_box_blur(const float *src, float *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            int base = r * stride;
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + base + c, vl);
                __riscv_vse32_v_f32m1(dst + base + c, v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    int slow = rows / 2;
    int radius = rows / 6;
    if (radius < 1) {
        radius = 1;
    }

    int band_begin = slow - radius;
    int band_end = slow + radius;

    if (band_begin < 1) {
        band_begin = 1;
    }
    if (band_end > rows - 2) {
        band_end = rows - 2;
    }

    const float scale = 1.0f / 9.0f;

    // Copy rows outside the band; copy only the band edges (c==0 and c==cols-1) for band rows.
    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        if (r < band_begin || r > band_end) {
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + base + c, vl);
                __riscv_vse32_v_f32m1(dst + base + c, v, vl);
                c += (int)vl;
            }
        } else {
            dst[base] = src[base];
            dst[base + (cols - 1)] = src[base + (cols - 1)];
        }
    }

    for (int r = band_begin; r <= band_end; ++r) {
        int up = (r - 1) * stride;
        int mid = r * stride;
        int down = (r + 1) * stride;

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vfloat32m1_t up_l = __riscv_vle32_v_f32m1(src + up + c - 1, vl);
            vfloat32m1_t up_m = __riscv_vle32_v_f32m1(src + up + c, vl);
            vfloat32m1_t up_r = __riscv_vle32_v_f32m1(src + up + c + 1, vl);

            vfloat32m1_t mid_l = __riscv_vle32_v_f32m1(src + mid + c - 1, vl);
            vfloat32m1_t mid_m = __riscv_vle32_v_f32m1(src + mid + c, vl);
            vfloat32m1_t mid_r = __riscv_vle32_v_f32m1(src + mid + c + 1, vl);

            vfloat32m1_t down_l = __riscv_vle32_v_f32m1(src + down + c - 1, vl);
            vfloat32m1_t down_m = __riscv_vle32_v_f32m1(src + down + c, vl);
            vfloat32m1_t down_r = __riscv_vle32_v_f32m1(src + down + c + 1, vl);

            vfloat32m1_t sum0 = __riscv_vfadd_vv_f32m1(up_l, up_m, vl);
            sum0 = __riscv_vfadd_vv_f32m1(sum0, up_r, vl);

            vfloat32m1_t sum1 = __riscv_vfadd_vv_f32m1(mid_l, mid_m, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, mid_r, vl);

            vfloat32m1_t sum2 = __riscv_vfadd_vv_f32m1(down_l, down_m, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, down_r, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(sum0, sum1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, sum2, vl);

            vfloat32m1_t out = __riscv_vfmul_vf_f32m1(sum, scale, vl);
            __riscv_vse32_v_f32m1(dst + mid + c, out, vl);

            c += (int)vl;
        }
    }
}
