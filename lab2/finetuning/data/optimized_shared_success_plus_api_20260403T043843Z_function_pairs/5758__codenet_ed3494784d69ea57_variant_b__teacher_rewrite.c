/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5758
 * Dataset record id: teacher::codenet_ed3494784d69ea57_variant_b::grounded_direct_v1
 * sample_id: codenet_ed3494784d69ea57_variant_b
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
void mirror_row_neighbor_sum(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int mirrored_c = cols - 1 - c;
            int center = row_base + mirrored_c;
            int left = (mirrored_c > 0) ? (center - 1) : center;
            int right = (mirrored_c + 1 < cols) ? (center + 1) : center;
            dst[row_base + c] = src[left] + src[center] + src[right];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_row_neighbor_sum(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row_src = src + (size_t)r * (size_t)cols;
        float *row_dst = dst + (size_t)r * (size_t)cols;

        if (cols == 1) {
            float x = row_src[0];
            row_dst[0] = x + x + x;
            continue;
        }

        if (row_src == row_dst) {
            float tmp[cols];
            tmp[0] = row_src[cols - 2] + row_src[cols - 1] + row_src[cols - 1];
            tmp[cols - 1] = row_src[0] + row_src[0] + row_src[1];

            int m = 1;
            while (m < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - m));
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(row_src + (m - 1), vl);
                vfloat32m1_t vcent = __riscv_vle32_v_f32m1(row_src + m, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(row_src + (m + 1), vl);
                vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(vleft, vcent, vl), vright, vl);
                __riscv_vsse32_v_f32m1(tmp + (cols - 1 - m), (ptrdiff_t)-(ptrdiff_t)sizeof(float), vsum, vl);
                m += (int)vl;
            }

            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(tmp + c, vl);
                __riscv_vse32_v_f32m1(row_dst + c, v, vl);
                c += (int)vl;
            }
        } else {
            row_dst[0] = row_src[cols - 2] + row_src[cols - 1] + row_src[cols - 1];
            row_dst[cols - 1] = row_src[0] + row_src[0] + row_src[1];

            int m = 1;
            while (m < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - m));
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(row_src + (m - 1), vl);
                vfloat32m1_t vcent = __riscv_vle32_v_f32m1(row_src + m, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(row_src + (m + 1), vl);
                vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(vleft, vcent, vl), vright, vl);
                __riscv_vsse32_v_f32m1(row_dst + (cols - 1 - m), (ptrdiff_t)-(ptrdiff_t)sizeof(float), vsum, vl);
                m += (int)vl;
            }
        }
    }
}
