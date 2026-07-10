/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3797
 * Dataset record id: teacher::codenet_91c37c6db96b9adc_variant_b::grounded_direct_v1
 * sample_id: codenet_91c37c6db96b9adc_variant_b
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
int aggregate_stencil_rows(const float *src,
                           int rows,
                           int cols,
                           const int *row_ids,
                           int row_count,
                           int block_cols,
                           float *dst)
{
    if (!src || !row_ids || !dst || rows <= 0 || cols <= 0 || row_count <= 0) {
        return 0;
    }
    if (block_cols <= 0) {
        block_cols = 16;
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = 0.0f;
    }

    int used = 0;
    for (int i = 0; i < row_count; ++i) {
        int r = row_ids[i];
        if (r < 0 || r >= rows) {
            continue;
        }

        int r_up = (r > 0) ? (r - 1) : r;
        int r_dn = (r + 1 < rows) ? (r + 1) : r;

        const float *up = src + r_up * cols;
        const float *mid = src + r * cols;
        const float *dn = src + r_dn * cols;

        for (int base = 0; base < cols; base += block_cols) {
            int end = base + block_cols;
            if (end > cols) {
                end = cols;
            }
            for (int c = base; c < end; ++c) {
                dst[c] += up[c] * 0.25f + mid[c] * 0.5f + dn[c] * 0.25f;
            }
        }
        used++;
    }

    if (used > 1) {
        float inv = 1.0f / (float)used;
        for (int c = 0; c < cols; ++c) {
            dst[c] *= inv;
        }
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int aggregate_stencil_rows(const float *src,
                           int rows,
                           int cols,
                           const int *row_ids,
                           int row_count,
                           int block_cols,
                           float *dst)
{
    if (!src || !row_ids || !dst || rows <= 0 || cols <= 0 || row_count <= 0) {
        return 0;
    }
    if (block_cols <= 0) {
        block_cols = 16;
    }

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        __riscv_vse32_v_f32m1(dst + c, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        c += (int)vl;
    }

    int used = 0;
    for (int i = 0; i < row_count; ++i) {
        int r = row_ids[i];
        if (r < 0 || r >= rows) {
            continue;
        }

        int r_up = (r > 0) ? (r - 1) : r;
        int r_dn = (r + 1 < rows) ? (r + 1) : r;

        const float *up = src + r_up * cols;
        const float *mid = src + r * cols;
        const float *dn = src + r_dn * cols;

        for (int base = 0; base < cols; base += block_cols) {
            int end = base + block_cols;
            if (end > cols) {
                end = cols;
            }

            for (int c = base; c < end; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + c, vl);
                vfloat32m1_t vup = __riscv_vle32_v_f32m1(up + c, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(mid + c, vl);
                vfloat32m1_t vdn = __riscv_vle32_v_f32m1(dn + c, vl);

                vfloat32m1_t vacc = __riscv_vfmul_vf_f32m1(vup, 0.25f, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, __riscv_vfmul_vf_f32m1(vmid, 0.5f, vl), vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, __riscv_vfmul_vf_f32m1(vdn, 0.25f, vl), vl);
                vdst = __riscv_vfadd_vv_f32m1(vdst, vacc, vl);

                __riscv_vse32_v_f32m1(dst + c, vdst, vl);
                c += (int)vl;
            }
        }
        used++;
    }

    if (used > 1) {
        float inv = 1.0f / (float)used;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + c, vl);
            vdst = __riscv_vfmul_vf_f32m1(vdst, inv, vl);
            __riscv_vse32_v_f32m1(dst + c, vdst, vl);
            c += (int)vl;
        }
    }

    return used;
}
