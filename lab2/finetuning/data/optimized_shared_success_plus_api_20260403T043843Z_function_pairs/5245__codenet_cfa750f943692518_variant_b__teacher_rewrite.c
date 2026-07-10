/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5245
 * Dataset record id: teacher::codenet_cfa750f943692518_variant_b::grounded_direct_v1
 * sample_id: codenet_cfa750f943692518_variant_b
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
void smooth_partitioned_neighborhood(const float *src, float *dst, int rows, int cols, int stride, float bias) {
    int r;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        int row_off = r * stride;
        while (c < cols) {
            dst[row_off + c] = src[row_off + c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            float sum = 0.0f;
            int dr = -1;
            while (dr <= 1) {
                int dc = -1;
                int base = (r + dr) * stride + c;
                while (dc <= 1) {
                    sum += src[base + dc];
                    dc++;
                }
                dr++;
            }
            dst[r * stride + c] = (sum / 9.0f) + bias;
            c++;
        }
        r++;
    }

    r = 1;
    while (r < rows - 1) {
        int left_idx = 1;
        int right_idx = cols - 2;
        float pivot = 0.0f;
        int c = 1;

        while (c < cols - 1) {
            pivot += dst[r * stride + c];
            c++;
        }
        pivot /= (float)(cols - 2);

        while (left_idx < right_idx) {
            while (left_idx <= right_idx && dst[r * stride + left_idx] <= pivot) {
                left_idx++;
            }
            while (left_idx <= right_idx && dst[r * stride + right_idx] > pivot) {
                right_idx--;
            }
            if (left_idx < right_idx) {
                float tmp = dst[r * stride + left_idx];
                dst[r * stride + left_idx] = dst[r * stride + right_idx];
                dst[r * stride + right_idx] = tmp;
                left_idx++;
                right_idx--;
            }
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_partitioned_neighborhood(const float *src, float *dst, int rows, int cols, int stride, float bias)
{
    int r;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        int row_off = r * stride;
        while (c < cols) {
            dst[row_off + c] = src[row_off + c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    {
        const float *src_last = src + (rows - 1) * stride + cols;
        float *dst_last = dst + (rows - 1) * stride + cols;
        uintptr_t src_begin = (uintptr_t)src;
        uintptr_t src_end = (uintptr_t)src_last;
        uintptr_t dst_begin = (uintptr_t)dst;
        uintptr_t dst_end = (uintptr_t)dst_last;
        int no_overlap = (src_end <= dst_begin) || (dst_end <= src_begin);

        if (no_overlap) {
            const float inv9 = 1.0f / 9.0f;
            r = 1;
            while (r < rows - 1) {
                const float *row_m1 = src + (r - 1) * stride;
                const float *row_0 = src + r * stride;
                const float *row_p1 = src + (r + 1) * stride;
                float *row_d = dst + r * stride;
                int i = 0;
                int n = cols - 2;

                while (i < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                    vfloat32m1_t sum = __riscv_vle32_v_f32m1(row_m1 + i, vl);
                    vfloat32m1_t t = __riscv_vle32_v_f32m1(row_m1 + i + 1, vl);

                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                    t = __riscv_vle32_v_f32m1(row_m1 + i + 2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

                    t = __riscv_vle32_v_f32m1(row_0 + i, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                    t = __riscv_vle32_v_f32m1(row_0 + i + 1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                    t = __riscv_vle32_v_f32m1(row_0 + i + 2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

                    t = __riscv_vle32_v_f32m1(row_p1 + i, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                    t = __riscv_vle32_v_f32m1(row_p1 + i + 1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                    t = __riscv_vle32_v_f32m1(row_p1 + i + 2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

                    sum = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                    sum = __riscv_vfadd_vf_f32m1(sum, bias, vl);
                    __riscv_vse32_v_f32m1(row_d + i + 1, sum, vl);

                    i += (int)vl;
                }
                r++;
            }
        } else {
            r = 1;
            while (r < rows - 1) {
                int c = 1;
                while (c < cols - 1) {
                    float sum = 0.0f;
                    int dr = -1;
                    while (dr <= 1) {
                        int dc = -1;
                        int base = (r + dr) * stride + c;
                        while (dc <= 1) {
                            sum += src[base + dc];
                            dc++;
                        }
                        dr++;
                    }
                    dst[r * stride + c] = (sum / 9.0f) + bias;
                    c++;
                }
                r++;
            }
        }
    }

    r = 1;
    while (r < rows - 1) {
        int left_idx = 1;
        int right_idx = cols - 2;
        int len = cols - 2;
        const float *row_p = dst + r * stride + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int c = 0;
        while (c < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row_p + c, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
            c += (int)vl;
        }

        vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, v0, vlmax);
        float pivot = __riscv_vfmv_f_s_f32m1_f32(vred) / (float)len;

        while (left_idx < right_idx) {
            while (left_idx <= right_idx && dst[r * stride + left_idx] <= pivot) {
                left_idx++;
            }
            while (left_idx <= right_idx && dst[r * stride + right_idx] > pivot) {
                right_idx--;
            }
            if (left_idx < right_idx) {
                float tmp = dst[r * stride + left_idx];
                dst[r * stride + left_idx] = dst[r * stride + right_idx];
                dst[r * stride + right_idx] = tmp;
                left_idx++;
                right_idx--;
            }
        }
        r++;
    }
}
