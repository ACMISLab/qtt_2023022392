/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5060
 * Dataset record id: teacher::codenet_c664bf5b729ed322_variant_b::grounded_direct_v1
 * sample_id: codenet_c664bf5b729ed322_variant_b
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
void periodic_neighborhood_dampen(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[r * cols + c];
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int stride = 2; stride * stride < limit; ++stride) {
        float pivot = src[stride * cols + stride];
        if (pivot <= 0.0f) {
            continue;
        }

        for (int r = stride * stride; r < rows; r += stride) {
            for (int c = stride * stride; c < cols; c += stride) {
                int r0 = (r > 0) ? r - 1 : r;
                int r1 = (r + 1 < rows) ? r + 1 : r;
                int c0 = (c > 0) ? c - 1 : c;
                int c1 = (c + 1 < cols) ? c + 1 : c;

                float sum = 0.0f;
                int count = 0;
                for (int nr = r0; nr <= r1; ++nr) {
                    for (int nc = c0; nc <= c1; ++nc) {
                        sum += src[nr * cols + nc];
                        ++count;
                    }
                }

                float local_avg = sum / (float)count;
                int idx = r * cols + c;
                if (local_avg < pivot) {
                    dst[idx] = 0.5f * dst[idx];
                } else {
                    dst[idx] = dst[idx] + 0.25f * (local_avg - pivot);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void periodic_neighborhood_dampen(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + i, vl);
        __riscv_vse32_v_f32m1(dst + i, v, vl);
        i += (int)vl;
    }

    int limit = rows < cols ? rows : cols;
    for (int stride = 2; stride * stride < limit; ++stride) {
        float pivot = src[stride * cols + stride];
        if (pivot <= 0.0f) {
            continue;
        }

        int ss = stride * stride;
        ptrdiff_t col_step_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

        for (int r = ss; r < rows; r += stride) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;

            int c_start = ss;
            int interior_points = 0;
            if (r1 != r && c_start <= cols - 2) {
                interior_points = ((cols - 2 - c_start) / stride) + 1;
            }

            int p = 0;
            while (p < interior_points) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_points - p));
                int c_base = c_start + p * stride;

                const float *s00 = src + r0 * cols + (c_base - 1);
                const float *s01 = src + r0 * cols + c_base;
                const float *s02 = src + r0 * cols + (c_base + 1);
                const float *s10 = src + r * cols + (c_base - 1);
                const float *s11 = src + r * cols + c_base;
                const float *s12 = src + r * cols + (c_base + 1);
                const float *s20 = src + r1 * cols + (c_base - 1);
                const float *s21 = src + r1 * cols + c_base;
                const float *s22 = src + r1 * cols + (c_base + 1);

                vfloat32m1_t sum = __riscv_vlse32_v_f32m1(s00, col_step_bytes, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s01, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s02, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s10, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s11, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s12, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s20, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s21, col_step_bytes, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vlse32_v_f32m1(s22, col_step_bytes, vl), vl);

                vfloat32m1_t vavg = __riscv_vfdiv_vf_f32m1(sum, 9.0f, vl);
                vfloat32m1_t vdst = __riscv_vlse32_v_f32m1(dst + r * cols + c_base, col_step_bytes, vl);

                vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vavg, pivot, vl);
                vfloat32m1_t vhalf = __riscv_vfmul_vf_f32m1(vdst, 0.5f, vl);
                vfloat32m1_t vdelta = __riscv_vfsub_vf_f32m1(vavg, pivot, vl);
                vfloat32m1_t vupd2 = __riscv_vfadd_vv_f32m1(vdst, __riscv_vfmul_vf_f32m1(vdelta, 0.25f, vl), vl);
                vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vupd2, vhalf, m_lt, vl);
                __riscv_vsse32_v_f32m1(dst + r * cols + c_base, col_step_bytes, vout, vl);

                p += (int)vl;
            }

            for (int c = c_start + p * stride; c < cols; c += stride) {
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                float sum = 0.0f;
                int count = 0;
                for (int nr = r0; nr <= r1; ++nr) {
                    for (int nc = c0; nc <= c1; ++nc) {
                        sum += src[nr * cols + nc];
                        ++count;
                    }
                }

                float local_avg = sum / (float)count;
                int idx = r * cols + c;
                if (local_avg < pivot) {
                    dst[idx] = 0.5f * dst[idx];
                } else {
                    dst[idx] = dst[idx] + 0.25f * (local_avg - pivot);
                }
            }
        }
    }
}
