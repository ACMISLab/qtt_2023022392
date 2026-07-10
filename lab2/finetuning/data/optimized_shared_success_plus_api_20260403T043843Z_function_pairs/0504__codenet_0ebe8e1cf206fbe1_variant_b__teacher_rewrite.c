/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0504
 * Dataset record id: teacher::codenet_0ebe8e1cf206fbe1_variant_b::grounded_direct_v1
 * sample_id: codenet_0ebe8e1cf206fbe1_variant_b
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
void reverse_neighborhood_mean(const float *src, float *dst, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float acc = 0.0f;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += src[row_base + cc];
                    ++count;
                }
            }

            dst[r * cols + (cols - 1 - c)] = (count > 0) ? (acc / (float)count) : 0.0f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_neighborhood_mean(const float *src, float *dst, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_start = (r > 0) ? (r - 1) : r;
        int row_end = (r + 1 < rows) ? (r + 1) : r;
        int valid_rows = row_end - row_start + 1;
        int dst_row_base = r * cols;

        {
            float acc = 0.0f;
            int count = 0;
            int c = 0;
            for (int rr = row_start; rr <= row_end; ++rr) {
                int row_base = rr * cols;
                int cc_end = (cols > 1) ? 1 : 0;
                for (int cc = 0; cc <= cc_end; ++cc) {
                    acc += src[row_base + cc];
                    ++count;
                }
            }
            dst[dst_row_base + (cols - 1 - c)] = (count > 0) ? (acc / (float)count) : 0.0f;
        }

        if (cols > 2) {
            float inv_count = 1.0f / (float)(valid_rows * 3);
            ptrdiff_t dst_stride = -(ptrdiff_t)sizeof(float);

            int c = 1;
            while (c <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                for (int rr = row_start; rr <= row_end; ++rr) {
                    const float *base = src + rr * cols + c;
                    vfloat32m1_t v0 = __riscv_vle32_v_f32m1(base - 1, vl);
                    vfloat32m1_t v1 = __riscv_vle32_v_f32m1(base, vl);
                    vfloat32m1_t v2 = __riscv_vle32_v_f32m1(base + 1, vl);

                    vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vsum, vl);
                }

                vfloat32m1_t vmean = __riscv_vfmul_vf_f32m1(vacc, inv_count, vl);
                float *out_base = dst + dst_row_base + (cols - 1 - c);
                __riscv_vsse32_v_f32m1(out_base, dst_stride, vmean, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            float acc = 0.0f;
            int count = 0;
            int c = cols - 1;
            for (int rr = row_start; rr <= row_end; ++rr) {
                int row_base = rr * cols;
                acc += src[row_base + (c - 1)];
                ++count;
                acc += src[row_base + c];
                ++count;
            }
            dst[dst_row_base + (cols - 1 - c)] = (count > 0) ? (acc / (float)count) : 0.0f;
        }
    }
}
