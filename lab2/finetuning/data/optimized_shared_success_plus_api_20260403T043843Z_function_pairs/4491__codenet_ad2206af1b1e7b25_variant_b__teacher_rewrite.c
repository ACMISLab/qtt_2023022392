/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4491
 * Dataset record id: teacher::codenet_ad2206af1b1e7b25_variant_b::grounded_direct_v1
 * sample_id: codenet_ad2206af1b1e7b25_variant_b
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
int masked_row_stencil_accumulate(unsigned int mask, int rows, int cols, const float *src, float *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = 0.0f;
    }

    int selected_rows = 0;
    for (int r = 0; r < rows; ++r) {
        if (mask & 1u) {
            ++selected_rows;
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int left = (c > 0) ? (idx - 1) : idx;
                int right = (c + 1 < cols) ? (idx + 1) : idx;
                dst[c] += src[left] + src[idx] + src[right];
            }
        }
        mask >>= 1u;
    }

    return selected_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int masked_row_stencil_accumulate(unsigned int mask, int rows, int cols, const float *src, float *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(dst + c, vz, vl);
        c += (int)vl;
    }

    int selected_rows = 0;
    for (int r = 0; r < rows; ++r) {
        if (mask & 1u) {
            ++selected_rows;
            const float *row = src + (long)r * (long)cols;

            if (cols == 1) {
                dst[0] += row[0] + row[0] + row[0];
            } else {
                dst[0] += row[0] + row[0] + row[1];

                int nmid = cols - 2;
                int i = 0;
                while (i < nmid) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(nmid - i));
                    vfloat32m1_t vlft = __riscv_vle32_v_f32m1(row + i, vl);
                    vfloat32m1_t vmid = __riscv_vle32_v_f32m1(row + i + 1, vl);
                    vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(row + i + 2, vl);
                    vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + i + 1, vl);

                    vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vrgt, vl);
                    vdst = __riscv_vfadd_vv_f32m1(vdst, vsum, vl);

                    __riscv_vse32_v_f32m1(dst + i + 1, vdst, vl);
                    i += (int)vl;
                }

                dst[cols - 1] += row[cols - 2] + row[cols - 1] + row[cols - 1];
            }
        }
        mask >>= 1u;
    }

    return selected_rows;
}
