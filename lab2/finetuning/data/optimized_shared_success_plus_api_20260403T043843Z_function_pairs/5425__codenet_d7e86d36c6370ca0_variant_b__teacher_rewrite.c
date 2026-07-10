/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5425
 * Dataset record id: teacher::codenet_d7e86d36c6370ca0_variant_b::grounded_direct_v1
 * sample_id: codenet_d7e86d36c6370ca0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void matrix_run_backtrack_accumulate(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int base = r * cols;
            int idx = base + c;

            if (src[idx] == 0.0f) {
                dst[idx] = 0.0f;
                c++;
                continue;
            }

            int left = c;
            int temp = c;
            while (temp + 1 < cols && src[base + temp + 1] != 0.0f) {
                temp++;
            }

            int right = temp;
            float suffix = 0.0f;
            while (temp >= left) {
                int p = base + temp;
                float center = src[p];
                float up = (r > 0) ? src[(r - 1) * cols + temp] : center;
                float down = (r + 1 < rows) ? src[(r + 1) * cols + temp] : center;
                float left_n = (temp > 0) ? src[p - 1] : center;
                float right_n = (temp + 1 < cols) ? src[p + 1] : center;

                suffix += center;
                dst[p] = 0.5f * suffix + 0.125f * (up + down + left_n + right_n);
                temp--;
            }

            c = right + 1;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_run_backtrack_accumulate(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) return;

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int c = 0;

        while (c < cols) {
            int idx = base + c;
            if (src[idx] == 0.0f) {
                dst[idx] = 0.0f;
                c++;
                continue;
            }

            int left = c;
            int temp = c;
            while (temp + 1 < cols && src[base + temp + 1] != 0.0f) {
                temp++;
            }

            int right = temp;
            float suffix = 0.0f;

            while (temp >= left) {
                int remaining = temp - left + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                int start = temp - (int)vl + 1;

                const float *row_ptr = src + base;
                const float *up_ptr = (r > 0) ? (src + (base - cols)) : row_ptr;
                const float *down_ptr = (r + 1 < rows) ? (src + (base + cols)) : row_ptr;

                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(row_ptr + start, vl);
                vfloat32m1_t vup = __riscv_vle32_v_f32m1(up_ptr + start, vl);
                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(down_ptr + start, vl);

                vfloat32m1_t vneigh = __riscv_vfadd_vv_f32m1(vup, vdown, vl);

                float left_fill = (start > 0) ? row_ptr[start - 1] : row_ptr[start];
                float right_fill =
                    (start + (int)vl < cols) ? row_ptr[start + (int)vl] : row_ptr[start + (int)vl - 1];

                vfloat32m1_t vleft = __riscv_vfslide1up_vf_f32m1(vcenter, left_fill, vl);
                vfloat32m1_t vright = __riscv_vfslide1down_vf_f32m1(vcenter, right_fill, vl);

                vneigh = __riscv_vfadd_vv_f32m1(vneigh, vleft, vl);
                vneigh = __riscv_vfadd_vv_f32m1(vneigh, vright, vl);

                int blk = (int)vl;
                float suffix_buf[blk];
                float s = suffix;
                for (int i = blk - 1; i >= 0; --i) {
                    s += row_ptr[start + i];
                    suffix_buf[i] = s;
                }
                suffix = s;
                vfloat32m1_t vsuf = __riscv_vle32_v_f32m1(suffix_buf, vl);

                vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vsuf, 0.5f, vl);
                vout = __riscv_vfmacc_vf_f32m1(vout, 0.125f, vneigh, vl);
                __riscv_vse32_v_f32m1(dst + base + start, vout, vl);

                temp = start - 1;
            }

            c = right + 1;
        }

        r++;
    }
}
