/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2492
 * Dataset record id: teacher::codenet_5a2bd5c3ab5364f8_variant_b::grounded_direct_v1
 * sample_id: codenet_5a2bd5c3ab5364f8_variant_b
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
int stencil3x3_and_row_order(const float *src, float *dst, int rows, int cols, int stride) {
    if (rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int up = (r - 1) * stride;
        int mid = r * stride;
        int down = (r + 1) * stride;
        for (int c = 1; c < cols - 1; ++c) {
            float sum =
                src[up + c - 1] + src[up + c] + src[up + c + 1] +
                src[mid + c - 1] + src[mid + c] + src[mid + c + 1] +
                src[down + c - 1] + src[down + c] + src[down + c + 1];
            dst[mid + c] = sum / 9.0f;
        }
    }

    int ordered = 1;
    for (int r = 1; r < rows - 1; ++r) {
        int base = r * stride;
        for (int c = 2; c < cols - 1; ++c) {
            if (dst[base + c] < dst[base + c - 1]) {
                ordered = 0;
            }
        }
    }

    return ordered;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stencil3x3_and_row_order(const float *src, float *dst, int rows, int cols, int stride)
{
    if (rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const float inv9 = 1.0f / 9.0f;
    for (int r = 1; r < rows - 1; ++r) {
        int up = (r - 1) * stride;
        int mid = r * stride;
        int down = (r + 1) * stride;

        const float *row_up = src + up;
        const float *row_mid = src + mid;
        const float *row_down = src + down;
        float *row_dst = dst + mid;

        int c = 1;
        int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            vfloat32m1_t up_l = __riscv_vle32_v_f32m1(row_up + c - 1, vl);
            vfloat32m1_t up_m = __riscv_vle32_v_f32m1(row_up + c, vl);
            vfloat32m1_t up_r = __riscv_vle32_v_f32m1(row_up + c + 1, vl);

            vfloat32m1_t mid_l = __riscv_vle32_v_f32m1(row_mid + c - 1, vl);
            vfloat32m1_t mid_m = __riscv_vle32_v_f32m1(row_mid + c, vl);
            vfloat32m1_t mid_r = __riscv_vle32_v_f32m1(row_mid + c + 1, vl);

            vfloat32m1_t down_l = __riscv_vle32_v_f32m1(row_down + c - 1, vl);
            vfloat32m1_t down_m = __riscv_vle32_v_f32m1(row_down + c, vl);
            vfloat32m1_t down_r = __riscv_vle32_v_f32m1(row_down + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(up_l, up_m, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, up_r, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, mid_l, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, mid_m, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, mid_r, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, down_l, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, down_m, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, down_r, vl);
            sum = __riscv_vfmul_vf_f32m1(sum, inv9, vl);

            __riscv_vse32_v_f32m1(row_dst + c, sum, vl);
            c += (int)vl;
        }
    }

    int ordered = 1;
    if (cols > 3) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 3));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int r = 1; r < rows - 1; ++r) {
            const float *row_dst = dst + (size_t)r * (size_t)stride;
            int c = 2;
            int end = cols - 1;
            while (c < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                vfloat32m1_t vcur = __riscv_vle32_v_f32m1(row_dst + c, vl);
                vfloat32m1_t vprev = __riscv_vle32_v_f32m1(row_dst + c - 1, vl);
                vbool32_t m_bad = __riscv_vmflt_vv_f32m1_b32(vcur, vprev, vl);
                vint32m1_t vbad = __riscv_vmerge_vxm_i32m1(vzero, 1, m_bad, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vbad, vl);
                c += (int)vl;
            }
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        ordered = (__riscv_vmv_x_s_i32m1_i32(vred) == 0);
    }

    return ordered;
}
