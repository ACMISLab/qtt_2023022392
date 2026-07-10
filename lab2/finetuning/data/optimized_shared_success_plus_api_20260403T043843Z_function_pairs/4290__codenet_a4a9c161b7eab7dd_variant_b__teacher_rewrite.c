/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4290
 * Dataset record id: teacher::codenet_a4a9c161b7eab7dd_variant_b::grounded_direct_v1
 * sample_id: codenet_a4a9c161b7eab7dd_variant_b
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
void scatter_lowbit_neighborhood(const float *src, float *dst, int rows, int cols, int stride, int start_row, int start_col, float scale) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }
    if (start_row < 1 || start_col < 1 || start_row > rows || start_col > cols) {
        return;
    }

    int r = start_row;
    while (r <= rows) {
        int c = start_col;
        while (c <= cols) {
            int row0 = r - 1;
            int col0 = c - 1;
            float local_sum = 0.0f;

            int rr = row0 - 1;
            while (rr <= row0 + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = col0 - 1;
                    while (cc <= col0 + 1) {
                        if (cc >= 0 && cc < cols) {
                            local_sum += src[rr * stride + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[row0 * stride + col0] += local_sum * scale;
            c += (c & -c);
        }
        r += (r & -r);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void scatter_lowbit_neighborhood(const float *src, float *dst, int rows, int cols, int stride, int start_row, int start_col, float scale)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }
    if (start_row < 1 || start_col < 1 || start_row > rows || start_col > cols) {
        return;
    }

    const long byte_stride = (long)stride * (long)sizeof(float);

    int r = start_row;
    while (r <= rows) {
        int c = start_col;
        while (c <= cols) {
            int row0 = r - 1;
            int col0 = c - 1;
            float local_sum = 0.0f;

            if (row0 > 0 && row0 + 1 < rows && col0 > 0 && col0 + 1 < cols) {
                const float *base = src + (row0 - 1) * stride + (col0 - 1);
                size_t vl = __riscv_vsetvl_e32m1(3);

                vfloat32m1_t v_col_m1 = __riscv_vlse32_v_f32m1(base, byte_stride, vl);
                vfloat32m1_t v_col_0 = __riscv_vlse32_v_f32m1(base + 1, byte_stride, vl);
                vfloat32m1_t v_col_p1 = __riscv_vlse32_v_f32m1(base + 2, byte_stride, vl);

                vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_col_m1, v_col_0, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_col_p1, vl);

                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(v_sum, vzero, vl);
                float sum_f = 0.0f;
                size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
                __riscv_vse32_v_f32m1(&sum_f, vred, vl1);
                local_sum = sum_f;
            } else {
                int rr = row0 - 1;
                while (rr <= row0 + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = col0 - 1;
                        while (cc <= col0 + 1) {
                            if (cc >= 0 && cc < cols) {
                                local_sum += src[rr * stride + cc];
                            }
                            cc++;
                        }
                    }
                    rr++;
                }
            }

            dst[row0 * stride + col0] += local_sum * scale;
            c += (c & -c);
        }
        r += (r & -r);
    }
}
