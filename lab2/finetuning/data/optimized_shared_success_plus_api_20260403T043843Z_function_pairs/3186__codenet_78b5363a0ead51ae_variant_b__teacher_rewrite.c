/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3186
 * Dataset record id: teacher::codenet_78b5363a0ead51ae_variant_b::grounded_direct_v1
 * sample_id: codenet_78b5363a0ead51ae_variant_b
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
void diffuse_zero_pivot_tiles(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int idx = 0; idx < rows * cols; ++idx) {
        dst[idx] = src[idx];
    }

    int row_limit = rows / 2;
    int col_limit = cols / 2;

    for (int i = 1; i <= row_limit; ++i) {
        for (int j = 1; j <= col_limit; ++j) {
            int pivot = i * cols + j;
            if (src[pivot] != 0.0f) {
                continue;
            }

            for (int r = i + i; r < rows; r += i) {
                int base = r * cols;
                int up_base = (r > 0 ? r - 1 : r) * cols;
                int down_base = (r + 1 < rows ? r + 1 : r) * cols;

                for (int c = j + j; c < cols; c += j) {
                    float sum = src[base + c];
                    sum += src[up_base + c];
                    sum += src[down_base + c];
                    if (c > 0) {
                        sum += src[base + c - 1];
                    }
                    if (c + 1 < cols) {
                        sum += src[base + c + 1];
                    }
                    dst[base + c] = sum * 0.2f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diffuse_zero_pivot_tiles(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + idx, vl);
        __riscv_vse32_v_f32m1(dst + idx, v, vl);
        idx += (int)vl;
    }

    int row_limit = rows / 2;
    int col_limit = cols / 2;

    for (int i = 1; i <= row_limit; ++i) {
        for (int j = 1; j <= col_limit; ++j) {
            int pivot = i * cols + j;
            if (src[pivot] != 0.0f) {
                continue;
            }

            for (int r = i + i; r < rows; r += i) {
                int base = r * cols;
                int up_base = (r > 0 ? r - 1 : r) * cols;
                int down_base = (r + 1 < rows ? r + 1 : r) * cols;

                int c = j + j;
                int limit = cols - 1;
                if (c < limit) {
                    int last = limit - 1;
                    int count = (last - c) / j + 1;
                    ptrdiff_t stride_bytes = (ptrdiff_t)j * (ptrdiff_t)sizeof(float);
                    int idx = 0;
                    while (idx < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                        int offset = c + idx * j;

                        vfloat32m1_t v_center = __riscv_vlse32_v_f32m1(src + base + offset, stride_bytes, vl);
                        vfloat32m1_t v_up = __riscv_vlse32_v_f32m1(src + up_base + offset, stride_bytes, vl);
                        vfloat32m1_t v_down = __riscv_vlse32_v_f32m1(src + down_base + offset, stride_bytes, vl);
                        vfloat32m1_t v_left = __riscv_vlse32_v_f32m1(src + base + offset - 1, stride_bytes, vl);
                        vfloat32m1_t v_right = __riscv_vlse32_v_f32m1(src + base + offset + 1, stride_bytes, vl);

                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(v_center, v_up, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, v_down, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, v_left, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, v_right, vl);
                        sum = __riscv_vfmul_vf_f32m1(sum, 0.2f, vl);

                        __riscv_vsse32_v_f32m1(dst + base + offset, stride_bytes, sum, vl);
                        idx += (int)vl;
                    }
                    c += count * j;
                }

                for (; c < cols; c += j) {
                    float sum = src[base + c];
                    sum += src[up_base + c];
                    sum += src[down_base + c];
                    if (c > 0) {
                        sum += src[base + c - 1];
                    }
                    if (c + 1 < cols) {
                        sum += src[base + c + 1];
                    }
                    dst[base + c] = sum * 0.2f;
                }
            }
        }
    }
}
