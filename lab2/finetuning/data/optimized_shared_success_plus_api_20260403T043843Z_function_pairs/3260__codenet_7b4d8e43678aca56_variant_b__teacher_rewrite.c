/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3260
 * Dataset record id: teacher::codenet_7b4d8e43678aca56_variant_b::grounded_direct_v1
 * sample_id: codenet_7b4d8e43678aca56_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void prime_band_box_blur(const float *src, float *dst, int rows, int cols, int tile, int *row_tag) {
    if (rows <= 0 || cols <= 0) return;
    if (tile <= 0) tile = 1;

    for (int r = 0; r < rows; ++r) {
        row_tag[r] = (r >= 2) ? 1 : 0;
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = 0.0f;
        }
    }

    for (int p = 2; p * p < rows; ++p) {
        if (row_tag[p]) {
            for (int drop = p + p; drop < rows; drop += p) {
                row_tag[drop] = 0;
            }
        }
    }

    for (int rb = 1; rb < rows - 1; rb += tile) {
        int r_end = rb + tile;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int cb = 1; cb < cols - 1; cb += tile) {
            int c_end = cb + tile;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = rb; r < r_end; ++r) {
                int up = (r - 1) * cols;
                int mid = r * cols;
                int down = (r + 1) * cols;

                for (int c = cb; c < c_end; ++c) {
                    int idx = mid + c;
                    if (row_tag[r]) {
                        float sum = src[up + c - 1] + src[up + c] + src[up + c + 1]
                                  + src[mid + c - 1] + src[mid + c] + src[mid + c + 1]
                                  + src[down + c - 1] + src[down + c] + src[down + c + 1];
                        dst[idx] = sum / 9.0f;
                    } else {
                        dst[idx] = src[idx];
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_band_box_blur(const float *src, float *dst, int rows, int cols, int tile, int *row_tag)
{
    if (rows <= 0 || cols <= 0) return;
    if (tile <= 0) tile = 1;

    for (int r = 0; r < rows; ++r) {
        row_tag[r] = (r >= 2) ? 1 : 0;
        int base = r * cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_f32m1(dst + base + c, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            c += (int)vl;
        }
    }

    for (int p = 2; p * p < rows; ++p) {
        if (row_tag[p]) {
            for (int drop = p + p; drop < rows; drop += p) {
                row_tag[drop] = 0;
            }
        }
    }

    for (int rb = 1; rb < rows - 1; rb += tile) {
        int r_end = rb + tile;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int cb = 1; cb < cols - 1; cb += tile) {
            int c_end = cb + tile;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = rb; r < r_end; ++r) {
                int up = (r - 1) * cols;
                int mid = r * cols;
                int down = (r + 1) * cols;

                int c = cb;
                if (row_tag[r]) {
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                        vfloat32m1_t u0 = __riscv_vle32_v_f32m1(src + up + c - 1, vl);
                        vfloat32m1_t u1 = __riscv_vle32_v_f32m1(src + up + c, vl);
                        vfloat32m1_t u2 = __riscv_vle32_v_f32m1(src + up + c + 1, vl);

                        vfloat32m1_t m0 = __riscv_vle32_v_f32m1(src + mid + c - 1, vl);
                        vfloat32m1_t m1 = __riscv_vle32_v_f32m1(src + mid + c, vl);
                        vfloat32m1_t m2 = __riscv_vle32_v_f32m1(src + mid + c + 1, vl);

                        vfloat32m1_t d0 = __riscv_vle32_v_f32m1(src + down + c - 1, vl);
                        vfloat32m1_t d1 = __riscv_vle32_v_f32m1(src + down + c, vl);
                        vfloat32m1_t d2 = __riscv_vle32_v_f32m1(src + down + c + 1, vl);

                        vfloat32m1_t s = __riscv_vfadd_vv_f32m1(u0, u1, vl);
                        s = __riscv_vfadd_vv_f32m1(s, u2, vl);
                        s = __riscv_vfadd_vv_f32m1(s, m0, vl);
                        s = __riscv_vfadd_vv_f32m1(s, m1, vl);
                        s = __riscv_vfadd_vv_f32m1(s, m2, vl);
                        s = __riscv_vfadd_vv_f32m1(s, d0, vl);
                        s = __riscv_vfadd_vv_f32m1(s, d1, vl);
                        s = __riscv_vfadd_vv_f32m1(s, d2, vl);
                        s = __riscv_vfdiv_vf_f32m1(s, 9.0f, vl);

                        __riscv_vse32_v_f32m1(dst + mid + c, s, vl);
                        c += (int)vl;
                    }
                } else {
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + mid + c, vl);
                        __riscv_vse32_v_f32m1(dst + mid + c, v, vl);
                        c += (int)vl;
                    }
                }
            }
        }
    }
}
