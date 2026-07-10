/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2958
 * Dataset record id: teacher::codenet_6d1df26657f5c046_variant_b::grounded_direct_v1
 * sample_id: codenet_6d1df26657f5c046_variant_b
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
void accumulate_trailing_block_sums(const float *src, float *dst, float *prefix, int rows, int cols, int block_h, int block_w) {
    if (!src || !dst || !prefix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int pitch = cols + 1;

    for (int c = 0; c <= cols; ++c) {
        prefix[c] = 0.0f;
    }
    for (int r = 1; r <= rows; ++r) {
        prefix[r * pitch] = 0.0f;
    }

    for (int r = 0; r < rows; ++r) {
        float row_acc = 0.0f;
        int src_base = r * cols;
        int up_base = r * pitch;
        int cur_base = (r + 1) * pitch;
        for (int c = 0; c < cols; ++c) {
            row_acc += src[src_base + c];
            prefix[cur_base + c + 1] = prefix[up_base + c + 1] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - block_h + 1;
        if (r0 < 0) {
            r0 = 0;
        }
        int r1 = r + 1;
        int out_base = r * cols;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - block_w + 1;
            if (c0 < 0) {
                c0 = 0;
            }
            int c1 = c + 1;

            float sum = prefix[r1 * pitch + c1]
                      - prefix[r0 * pitch + c1]
                      - prefix[r1 * pitch + c0]
                      + prefix[r0 * pitch + c0];

            dst[out_base + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_trailing_block_sums(const float *src, float *dst, float *prefix, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || !prefix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int pitch = cols + 1;

    for (int c = 0; c <= cols; ++c) {
        prefix[c] = 0.0f;
    }
    for (int r = 1; r <= rows; ++r) {
        prefix[r * pitch] = 0.0f;
    }

    for (int r = 0; r < rows; ++r) {
        float row_acc = 0.0f;
        int src_base = r * cols;
        int up_base = r * pitch;
        int cur_base = (r + 1) * pitch;
        for (int c = 0; c < cols; ++c) {
            row_acc += src[src_base + c];
            prefix[cur_base + c + 1] = prefix[up_base + c + 1] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - block_h + 1;
        if (r0 < 0) {
            r0 = 0;
        }
        int r1 = r + 1;
        float *out_row = dst + r * cols;
        const float *p_r1 = prefix + r1 * pitch;
        const float *p_r0 = prefix + r0 * pitch;

        int left = block_w - 1;
        if (left > cols) {
            left = cols;
        }

        for (int c = 0; c < left; ++c) {
            int c1 = c + 1;
            float sum = p_r1[c1] - p_r0[c1] - p_r1[0] + p_r0[0];
            out_row[c] = sum;
        }

        for (int c = left; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t a = __riscv_vle32_v_f32m1(p_r1 + c + 1, vl);
            vfloat32m1_t b = __riscv_vle32_v_f32m1(p_r0 + c + 1, vl);
            vfloat32m1_t c0 = __riscv_vle32_v_f32m1(p_r1 + c - left, vl);
            vfloat32m1_t d = __riscv_vle32_v_f32m1(p_r0 + c - left, vl);

            vfloat32m1_t sum = __riscv_vfsub_vv_f32m1(a, b, vl);
            sum = __riscv_vfsub_vv_f32m1(sum, c0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d, vl);

            __riscv_vse32_v_f32m1(out_row + c, sum, vl);
            c += (int)vl;
        }
    }
}
