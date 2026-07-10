/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6863
 * Dataset record id: teacher::codenet_69f5a2e9cd7e6095_variant_b::grounded_direct_v1
 * sample_id: codenet_69f5a2e9cd7e6095_variant_b
 * split: val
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
void layered_neighbor_blend(const float *src, float *dst, int rows, int cols, int levels)
{
    if (rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float acc = 0.0f;
            float wsum = 0.0f;

            for (int n = 0; n < levels; ++n) {
                int rr = r - n;
                if (rr < 0) {
                    break;
                }

                const float *row = src + rr * cols;
                for (int i = 0; i < 10; ++i) {
                    int cc = c - i;
                    if (cc < 0) {
                        break;
                    }
                    float w = 1.0f / (float)(1 + n + i);
                    acc += row[cc] * w;
                    wsum += w;
                }
            }

            dst[r * cols + c] = (wsum > 0.0f) ? (acc / wsum) : src[r * cols + c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void layered_neighbor_blend(const float *src, float *dst, int rows, int cols, int levels)
{
    if (rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        float *out_row = dst + r * cols;
        int max_n = levels - 1;
        if (max_n > r) {
            max_n = r;
        }
        float wsum_full = 0.0f;
        for (int n = 0; n <= max_n; ++n) {
            for (int ii = 0; ii < 10; ++ii) {
                wsum_full += 1.0f / (float)(1 + n + ii);
            }
        }

        int c = 0;
        int scalar_prefix = cols < 9 ? cols : 9;
        for (; c < scalar_prefix; ++c) {
            float acc = 0.0f;
            float wsum = 0.0f;

            for (int n = 0; n <= max_n; ++n) {
                const float *row = src + (r - n) * cols;
                for (int i = 0; i < 10; ++i) {
                    int cc = c - i;
                    if (cc < 0) {
                        break;
                    }
                    float w = 1.0f / (float)(1 + n + i);
                    acc += row[cc] * w;
                    wsum += w;
                }
            }

            out_row[c] = (wsum > 0.0f) ? (acc / wsum) : src[r * cols + c];
        }

        float inv_wsum_full = (wsum_full > 0.0f) ? (1.0f / wsum_full) : 0.0f;
        for (; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            for (int n = 0; n <= max_n; ++n) {
                const float *row = src + (r - n) * cols;
                for (int i = 0; i < 10; ++i) {
                    float w = 1.0f / (float)(1 + n + i);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row + (c - i), vl);
                    vacc = __riscv_vfmacc_vf_f32m1(vacc, w, v, vl);
                }
            }

            if (wsum_full > 0.0f) {
                vacc = __riscv_vfmul_vf_f32m1(vacc, inv_wsum_full, vl);
                __riscv_vse32_v_f32m1(out_row + c, vacc, vl);
            } else {
                vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + r * cols + c, vl);
                __riscv_vse32_v_f32m1(out_row + c, vsrc, vl);
            }

            c += (int)vl;
        }
    }
}
