/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4373
 * Dataset record id: teacher::codenet_a86806f7c1021850_variant_b::grounded_direct_v1
 * sample_id: codenet_a86806f7c1021850_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void block_weighted_smooth(const float *src, float *dst, int rows, int cols, int stride)
{
    int r;
    int c;
    int br;
    int bc;

    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        const float *srow = src + r * stride;
        float *drow = dst + r * stride;
        for (c = 0; c < cols; ++c) {
            drow[c] = srow[c];
        }
    }

    for (r = 1; r < rows - 1; r += 2) {
        for (c = 1; c < cols - 1; c += 2) {
            for (br = 0; br < 2 && (r + br) < rows - 1; ++br) {
                int rr = r + br;
                const float *row_up = src + (rr - 1) * stride;
                const float *row_mid = src + rr * stride;
                const float *row_dn = src + (rr + 1) * stride;
                float *row_out = dst + rr * stride;

                for (bc = 0; bc < 2 && (c + bc) < cols - 1; ++bc) {
                    int cc = c + bc;
                    float axial = row_up[cc] + row_dn[cc] + row_mid[cc - 1] + row_mid[cc + 1];
                    float diag = row_up[cc - 1] + row_up[cc + 1] + row_dn[cc - 1] + row_dn[cc + 1];
                    row_out[cc] = (row_mid[cc] * 5.0f + axial * 2.0f + diag) / 17.0f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_weighted_smooth(const float *src, float *dst, int rows, int cols, int stride)
{
    int r;
    int c;

    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const float inv17 = 0.058823529411764705f;

    for (r = 0; r < rows; ++r) {
        const float *srow = src + (ptrdiff_t)r * stride;
        float *drow = dst + (ptrdiff_t)r * stride;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(srow + c, vl);
            __riscv_vse32_v_f32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    for (r = 1; r < rows - 1; ++r) {
        const float *row_up = src + (ptrdiff_t)(r - 1) * stride;
        const float *row_mid = src + (ptrdiff_t)r * stride;
        const float *row_dn = src + (ptrdiff_t)(r + 1) * stride;
        float *row_out = dst + (ptrdiff_t)r * stride;

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vfloat32m1_t v_mid = __riscv_vle32_v_f32m1(row_mid + c, vl);
            vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_up + c, vl);
            vfloat32m1_t v_dn = __riscv_vle32_v_f32m1(row_dn + c, vl);
            vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_mid + (c - 1), vl);
            vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_mid + (c + 1), vl);

            vfloat32m1_t v_up_left = __riscv_vle32_v_f32m1(row_up + (c - 1), vl);
            vfloat32m1_t v_up_right = __riscv_vle32_v_f32m1(row_up + (c + 1), vl);
            vfloat32m1_t v_dn_left = __riscv_vle32_v_f32m1(row_dn + (c - 1), vl);
            vfloat32m1_t v_dn_right = __riscv_vle32_v_f32m1(row_dn + (c + 1), vl);

            vfloat32m1_t axial = __riscv_vfadd_vv_f32m1(v_up, v_dn, vl);
            axial = __riscv_vfadd_vv_f32m1(axial, v_left, vl);
            axial = __riscv_vfadd_vv_f32m1(axial, v_right, vl);

            vfloat32m1_t diag = __riscv_vfadd_vv_f32m1(v_up_left, v_up_right, vl);
            diag = __riscv_vfadd_vv_f32m1(diag, v_dn_left, vl);
            diag = __riscv_vfadd_vv_f32m1(diag, v_dn_right, vl);

            vfloat32m1_t out = __riscv_vfmul_vf_f32m1(v_mid, 5.0f, vl);
            out = __riscv_vfadd_vv_f32m1(out, __riscv_vfmul_vf_f32m1(axial, 2.0f, vl), vl);
            out = __riscv_vfadd_vv_f32m1(out, diag, vl);
            out = __riscv_vfmul_vf_f32m1(out, inv17, vl);

            __riscv_vse32_v_f32m1(row_out + c, out, vl);
            c += (int)vl;
        }
    }
}
