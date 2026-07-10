/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3371
 * Dataset record id: teacher::codenet_806c75bbecc614d3_variant_b::grounded_direct_v1
 * sample_id: codenet_806c75bbecc614d3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void topk_3x3_neighborhood_mean(const float *src, float *dst, int rows, int cols, int k) {
    int r, c, dr, dc, i, j;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (k < 1) {
        k = 1;
    } else if (k > 9) {
        k = 9;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r * cols + c] = src[r * cols + c];
            } else {
                float window[9];
                int idx = 0;
                float sum = 0.0f;

                for (dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols + (c - 1);
                    for (dc = 0; dc < 3; ++dc) {
                        window[idx++] = src[base + dc];
                    }
                }

                for (i = 0; i < k; ++i) {
                    int best = i;
                    for (j = i + 1; j < 9; ++j) {
                        if (window[j] > window[best]) {
                            best = j;
                        }
                    }
                    if (best != i) {
                        float t = window[i];
                        window[i] = window[best];
                        window[best] = t;
                    }
                    sum += window[i];
                }

                dst[r * cols + c] = sum / (float)k;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void topk_3x3_neighborhood_mean(const float *src, float *dst, int rows, int cols, int k)
{
    int r, c, i, j;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (k < 1) {
        k = 1;
    } else if (k > 9) {
        k = 9;
    }

    if (rows == 1 || cols == 1) {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + idx, vl);
            __riscv_vse32_v_f32m1(dst + idx, v, vl);
            idx += (int)vl;
        }
        return;
    }

    {
        int idx = 0;
        while (idx < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - idx));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + idx, vl);
            __riscv_vse32_v_f32m1(dst + idx, v, vl);
            idx += (int)vl;
        }
    }

    {
        int base = (rows - 1) * cols;
        int idx = 0;
        while (idx < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - idx));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + base + idx, vl);
            __riscv_vse32_v_f32m1(dst + base + idx, v, vl);
            idx += (int)vl;
        }
    }

    for (r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        dst[row_base] = src[row_base];
        dst[row_base + cols - 1] = src[row_base + cols - 1];

        if (k == 9) {
            const float *top = src + (r - 1) * cols;
            const float *mid = src + r * cols;
            const float *bot = src + (r + 1) * cols;
            const float inv9 = 1.0f / 9.0f;

            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vfloat32m1_t t0 = __riscv_vle32_v_f32m1(top + (c - 1), vl);
                vfloat32m1_t t1 = __riscv_vle32_v_f32m1(top + c, vl);
                vfloat32m1_t t2 = __riscv_vle32_v_f32m1(top + (c + 1), vl);

                vfloat32m1_t m0 = __riscv_vle32_v_f32m1(mid + (c - 1), vl);
                vfloat32m1_t m1 = __riscv_vle32_v_f32m1(mid + c, vl);
                vfloat32m1_t m2 = __riscv_vle32_v_f32m1(mid + (c + 1), vl);

                vfloat32m1_t b0 = __riscv_vle32_v_f32m1(bot + (c - 1), vl);
                vfloat32m1_t b1 = __riscv_vle32_v_f32m1(bot + c, vl);
                vfloat32m1_t b2 = __riscv_vle32_v_f32m1(bot + (c + 1), vl);

                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(t0, t1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, t2, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, m0, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, m1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, m2, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);

                vfloat32m1_t mean = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                __riscv_vse32_v_f32m1(dst + row_base + c, mean, vl);

                c += (int)vl;
            }
        } else {
            for (c = 1; c < cols - 1; ++c) {
                float window[9];
                const float *p0 = src + (r - 1) * cols + (c - 1);
                const float *p1 = src + r * cols + (c - 1);
                const float *p2 = src + (r + 1) * cols + (c - 1);

                window[0] = p0[0];
                window[1] = p0[1];
                window[2] = p0[2];
                window[3] = p1[0];
                window[4] = p1[1];
                window[5] = p1[2];
                window[6] = p2[0];
                window[7] = p2[1];
                window[8] = p2[2];

                float sum = 0.0f;
                for (i = 0; i < k; ++i) {
                    int best = i;
                    for (j = i + 1; j < 9; ++j) {
                        if (window[j] > window[best]) {
                            best = j;
                        }
                    }
                    if (best != i) {
                        float t = window[i];
                        window[i] = window[best];
                        window[best] = t;
                    }
                    sum += window[i];
                }
                dst[row_base + c] = sum / (float)k;
            }
        }
    }
}
