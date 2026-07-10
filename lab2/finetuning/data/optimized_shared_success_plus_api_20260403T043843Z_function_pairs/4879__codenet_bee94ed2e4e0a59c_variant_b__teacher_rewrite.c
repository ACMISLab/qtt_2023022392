/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4879
 * Dataset record id: teacher::codenet_bee94ed2e4e0a59c_variant_b::grounded_direct_v1
 * sample_id: codenet_bee94ed2e4e0a59c_variant_b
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
int smooth_matrix_3x3(const float *src, float *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
            } else {
                const float *row_prev = src + (r - 1) * stride;
                const float *row_cur = src + r * stride;
                const float *row_next = src + (r + 1) * stride;

                float sum = 0.0f;
                sum += row_prev[c - 1];
                sum += 2.0f * row_prev[c];
                sum += row_prev[c + 1];
                sum += 2.0f * row_cur[c - 1];
                sum += 4.0f * row_cur[c];
                sum += 2.0f * row_cur[c + 1];
                sum += row_next[c - 1];
                sum += 2.0f * row_next[c];
                sum += row_next[c + 1];

                dst[idx] = sum * 0.0625f;
            }
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_3x3(const float *src, float *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        const float *src_row = src + r * stride;
        float *dst_row = dst + r * stride;

        if (r == 0 || r == rows - 1) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + c, vl);
                __riscv_vse32_v_f32m1(dst_row + c, v, vl);
                c += (int)vl;
            }
            continue;
        }

        dst_row[0] = src_row[0];
        if (cols > 1) {
            dst_row[cols - 1] = src_row[cols - 1];
        }

        if (cols <= 2) {
            continue;
        }

        const float *row_prev = src + (r - 1) * stride;
        const float *row_cur = src + r * stride;
        const float *row_next = src + (r + 1) * stride;

        int c = 1;
        const int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            vfloat32m1_t p_l = __riscv_vle32_v_f32m1(row_prev + (c - 1), vl);
            vfloat32m1_t p_m = __riscv_vle32_v_f32m1(row_prev + c, vl);
            vfloat32m1_t p_r = __riscv_vle32_v_f32m1(row_prev + (c + 1), vl);

            vfloat32m1_t c_l = __riscv_vle32_v_f32m1(row_cur + (c - 1), vl);
            vfloat32m1_t c_m = __riscv_vle32_v_f32m1(row_cur + c, vl);
            vfloat32m1_t c_r = __riscv_vle32_v_f32m1(row_cur + (c + 1), vl);

            vfloat32m1_t n_l = __riscv_vle32_v_f32m1(row_next + (c - 1), vl);
            vfloat32m1_t n_m = __riscv_vle32_v_f32m1(row_next + c, vl);
            vfloat32m1_t n_r = __riscv_vle32_v_f32m1(row_next + (c + 1), vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(p_l, p_r, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, n_l, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, n_r, vl);

            sum = __riscv_vfmacc_vf_f32m1(sum, 2.0f, p_m, vl);
            sum = __riscv_vfmacc_vf_f32m1(sum, 2.0f, c_l, vl);
            sum = __riscv_vfmacc_vf_f32m1(sum, 4.0f, c_m, vl);
            sum = __riscv_vfmacc_vf_f32m1(sum, 2.0f, c_r, vl);
            sum = __riscv_vfmacc_vf_f32m1(sum, 2.0f, n_m, vl);

            sum = __riscv_vfmul_vf_f32m1(sum, 0.0625f, vl);
            __riscv_vse32_v_f32m1(dst_row + c, sum, vl);

            c += (int)vl;
        }
    }

    return 0;
}
