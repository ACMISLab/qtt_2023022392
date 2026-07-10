/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0450
 * Dataset record id: teacher::codenet_0a9a3c8230c0bf17_variant_b::grounded_direct_v1
 * sample_id: codenet_0a9a3c8230c0bf17_variant_b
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
void box_blur_3x3_scalar(const float *src, float *dst, int rows, int cols, int stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            float sum = 0.0f;
            int count = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                            count++;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r * stride + c] = sum / (float)count;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box_blur_3x3_scalar(const float *src, float *dst, int rows, int cols, int stride)
{
    const float inv9 = 1.0f / 9.0f;
    int r = 0;
    while (r < rows) {
        if (src != dst && r > 0 && r + 1 < rows && cols > 2) {
            int c = 0;
            float sum0 = 0.0f;
            int count0 = 0;
            int rr0 = r - 1;
            while (rr0 <= r + 1) {
                if (rr0 >= 0 && rr0 < rows) {
                    int cc0 = c - 1;
                    while (cc0 <= c + 1) {
                        if (cc0 >= 0 && cc0 < cols) {
                            sum0 += src[rr0 * stride + cc0];
                            count0++;
                        }
                        cc0++;
                    }
                }
                rr0++;
            }
            dst[r * stride + c] = sum0 / (float)count0;

            const float *row_m1 = src + (r - 1) * stride;
            const float *row_0 = src + r * stride;
            const float *row_p1 = src + (r + 1) * stride;
            float *row_dst = dst + r * stride;

            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vfloat32m1_t sumv = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_m1 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_m1 + c + 1, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_0 + c - 1, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_0 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_0 + c + 1, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_p1 + c - 1, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_p1 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_p1 + c + 1, vl), vl);
                vfloat32m1_t avgv = __riscv_vfmul_vf_f32m1(sumv, inv9, vl);
                __riscv_vse32_v_f32m1(row_dst + c, avgv, vl);
                c += (int)vl;
            }

            c = cols - 1;
            float sum1 = 0.0f;
            int count1 = 0;
            int rr1 = r - 1;
            while (rr1 <= r + 1) {
                if (rr1 >= 0 && rr1 < rows) {
                    int cc1 = c - 1;
                    while (cc1 <= c + 1) {
                        if (cc1 >= 0 && cc1 < cols) {
                            sum1 += src[rr1 * stride + cc1];
                            count1++;
                        }
                        cc1++;
                    }
                }
                rr1++;
            }
            dst[r * stride + c] = sum1 / (float)count1;
        } else {
            int c = 0;
            while (c < cols) {
                float sum = 0.0f;
                int count = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                sum += src[rr * stride + cc];
                                count++;
                            }
                            cc++;
                        }
                    }
                    rr++;
                }
                dst[r * stride + c] = sum / (float)count;
                c++;
            }
        }
        r++;
    }
}
