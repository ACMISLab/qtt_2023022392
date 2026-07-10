/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6599
 * Dataset record id: teacher::codenet_218f4c68ad9aec94_variant_b::typed_lane_retry_v1
 * sample_id: codenet_218f4c68ad9aec94_variant_b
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
void neighborhood_sieve_filter(const float *src, float *dst, unsigned char *mask, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        mask[i] = 1;
        dst[i] = src[i];
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int limit = (rows < cols) ? rows : cols;
    for (int p = 2; p * p < limit; ++p) {
        int pivot = p * cols + p;
        if (mask[pivot] == 0) {
            continue;
        }

        for (int r = p; r < rows; r += p) {
            for (int c = p; c < cols; c += p) {
                if (r == p && c == p) {
                    continue;
                }
                mask[r * cols + c] = 0;
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            if (mask[idx]) {
                float acc = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        acc += src[base + c + dc];
                    }
                }
                dst[idx] = acc * (1.0f / 9.0f);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_sieve_filter(const float *src, float *dst, unsigned char *mask, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        mask[i] = 1;
        dst[i] = src[i];
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int limit = (rows < cols) ? rows : cols;
    for (int p = 2; p * p < limit; ++p) {
        int pivot = p * cols + p;
        if (mask[pivot] == 0) {
            continue;
        }

        for (int r = p; r < rows; r += p) {
            for (int c = p; c < cols; c += p) {
                if (r == p && c == p) {
                    continue;
                }
                mask[r * cols + c] = 0;
            }
        }
    }

    const float inv9 = 1.0f / 9.0f;
    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        int c = 1;
        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);

            const float *top = src + (r - 1) * cols + c;
            const float *mid = src + r * cols + c;
            const float *bot = src + (r + 1) * cols + c;

            vfloat32m4_t sum = __riscv_vle32_v_f32m4(top - 1, vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(top, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(top + 1, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(mid - 1, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(mid, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(mid + 1, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bot - 1, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bot, vl), vl);
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bot + 1, vl), vl);

            vfloat32m4_t avg = __riscv_vfmul_vf_f32m4(sum, inv9, vl);

            vuint8m1_t v_m = __riscv_vle8_v_u8m1(mask + row_base + c, vl);
            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(v_m, 0, vl);
            vfloat32m4_t v_src = __riscv_vle32_v_f32m4(mid, vl);
            vfloat32m4_t out = __riscv_vmerge_vvm_f32m4(v_src, avg, m_keep, vl);
            __riscv_vse32_v_f32m4(dst + row_base + c, out, vl);

            c += (int)vl;
        }
    }
}
