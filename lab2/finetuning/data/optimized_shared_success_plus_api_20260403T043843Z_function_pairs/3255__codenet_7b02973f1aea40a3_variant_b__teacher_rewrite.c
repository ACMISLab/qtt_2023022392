/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3255
 * Dataset record id: teacher::codenet_7b02973f1aea40a3_variant_b::grounded_direct_v1
 * sample_id: codenet_7b02973f1aea40a3_variant_b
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
double overlap_block_product_score(const float *mat_a, const float *mat_b, int rows, int cols, int stride, float bias) {
    double ret = 1.0;

    if (mat_a == 0 || mat_b == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return ret;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * stride + j;
            float a_val = mat_a[idx];
            float b_val = mat_b[idx];

            if (a_val == 0.0f && b_val == 0.0f) {
                continue;
            }

            float diff = a_val - b_val;
            if (diff < 0.0f) diff = -diff;

            int br = (i / 2) * 2;
            int bc = (j / 2) * 2;
            float block_sum = 0.0f;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                int base = r * stride;
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    float va = mat_a[base + c];
                    float vb = mat_b[base + c];
                    if (va < 0.0f) va = -va;
                    if (vb < 0.0f) vb = -vb;
                    block_sum += 0.5f * (va + vb);
                }
            }

            float center = a_val + b_val;
            if (center < 0.0f) center = -center;

            ret *= 1.0 + ((double)center + (double)bias) /
                         (1.0 + (double)diff + 0.1 * (double)block_sum);

            if (ret > 1e180) {
                ret *= 1e-120;
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double overlap_block_product_score(const float *mat_a, const float *mat_b, int rows, int cols, int stride, float bias)
{
    double ret = 1.0;

    if (mat_a == 0 || mat_b == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return ret;
    }

    const int blocks_per_row = (cols + 1) >> 1;
    float block_sums[blocks_per_row];

    for (int i = 0; i < rows; ++i) {
        if ((i & 1) == 0) {
            const int br = i;
            const float *a0 = mat_a + (int64_t)br * stride;
            const float *b0 = mat_b + (int64_t)br * stride;
            const float *a1 =
                (br + 1 < rows) ? (mat_a + (int64_t)(br + 1) * stride) : 0;
            const float *b1 =
                (br + 1 < rows) ? (mat_b + (int64_t)(br + 1) * stride) : 0;

            const int full_blocks = cols >> 1;
            int blk = 0;
            while (blk < full_blocks) {
                size_t vl =
                    __riscv_vsetvl_e32m1((size_t)(full_blocks - blk));

                vfloat32m1x2_t va0 =
                    __riscv_vlseg2e32_v_f32m1x2(a0 + (blk << 1), vl);
                vfloat32m1x2_t vb0 =
                    __riscv_vlseg2e32_v_f32m1x2(b0 + (blk << 1), vl);

                vfloat32m1_t a0_c0 =
                    __riscv_vfabs_v_f32m1(va0.__val[0], vl);
                vfloat32m1_t a0_c1 =
                    __riscv_vfabs_v_f32m1(va0.__val[1], vl);
                vfloat32m1_t b0_c0 =
                    __riscv_vfabs_v_f32m1(vb0.__val[0], vl);
                vfloat32m1_t b0_c1 =
                    __riscv_vfabs_v_f32m1(vb0.__val[1], vl);

                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0_c0, b0_c0, vl);
                sum = __riscv_vfmul_vf_f32m1(sum, 0.5f, vl);
                vfloat32m1_t t = __riscv_vfadd_vv_f32m1(a0_c1, b0_c1, vl);
                t = __riscv_vfmul_vf_f32m1(t, 0.5f, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

                if (a1 != 0) {
                    vfloat32m1x2_t va1 =
                        __riscv_vlseg2e32_v_f32m1x2(a1 + (blk << 1), vl);
                    vfloat32m1x2_t vb1 =
                        __riscv_vlseg2e32_v_f32m1x2(b1 + (blk << 1), vl);

                    vfloat32m1_t a1_c0 =
                        __riscv_vfabs_v_f32m1(va1.__val[0], vl);
                    vfloat32m1_t a1_c1 =
                        __riscv_vfabs_v_f32m1(va1.__val[1], vl);
                    vfloat32m1_t b1_c0 =
                        __riscv_vfabs_v_f32m1(vb1.__val[0], vl);
                    vfloat32m1_t b1_c1 =
                        __riscv_vfabs_v_f32m1(vb1.__val[1], vl);

                    t = __riscv_vfadd_vv_f32m1(a1_c0, b1_c0, vl);
                    t = __riscv_vfmul_vf_f32m1(t, 0.5f, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                    t = __riscv_vfadd_vv_f32m1(a1_c1, b1_c1, vl);
                    t = __riscv_vfmul_vf_f32m1(t, 0.5f, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
                }

                __riscv_vse32_v_f32m1(block_sums + blk, sum, vl);
                blk += (int)vl;
            }

            if ((cols & 1) != 0) {
                const int bc = cols - 1;
                float bs = 0.0f;
                for (int r = br; r < br + 2 && r < rows; ++r) {
                    int base = r * stride;
                    float va = mat_a[base + bc];
                    float vb = mat_b[base + bc];
                    if (va < 0.0f) va = -va;
                    if (vb < 0.0f) vb = -vb;
                    bs += 0.5f * (va + vb);
                }
                block_sums[full_blocks] = bs;
            }
        }

        const float *row_a = mat_a + (int64_t)i * stride;
        const float *row_b = mat_b + (int64_t)i * stride;
        for (int j = 0; j < cols; ++j) {
            float a_val = row_a[j];
            float b_val = row_b[j];

            if (a_val == 0.0f && b_val == 0.0f) {
                continue;
            }

            float diff = a_val - b_val;
            if (diff < 0.0f) diff = -diff;

            float center = a_val + b_val;
            if (center < 0.0f) center = -center;

            float block_sum = block_sums[j >> 1];
            ret *= 1.0 + ((double)center + (double)bias) /
                             (1.0 + (double)diff + 0.1 * (double)block_sum);

            if (ret > 1e180) {
                ret *= 1e-120;
            }
        }
    }

    return ret;
}
