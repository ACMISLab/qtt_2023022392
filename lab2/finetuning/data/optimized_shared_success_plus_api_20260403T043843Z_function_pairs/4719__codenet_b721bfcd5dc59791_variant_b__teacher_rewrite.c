/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4719
 * Dataset record id: teacher::codenet_b721bfcd5dc59791_variant_b::grounded_direct_v1
 * sample_id: codenet_b721bfcd5dc59791_variant_b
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
int sieve_guided_block_smooth(const float *src, float *dst, int rows, int cols, int last_limit, unsigned char *active_row)
{
    if (!src || !dst || !active_row || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        active_row[r] = 1;
        for (int c = 0; c < cols; ++c) {
            dst[r * cols + c] = 0.0f;
        }
    }

    active_row[0] = 0;
    if (rows > 1) {
        active_row[1] = 0;
    }
    if (last_limit < 0) {
        last_limit = 0;
    }

    int chosen = 0;
    for (int i = 2; i < rows; ++i) {
        if (!active_row[i]) {
            continue;
        }
        ++chosen;

        int block_base = (i / 4) * 4;
        int block_end = block_base + 4;
        if (block_end > rows) {
            block_end = rows;
        }

        for (int br = block_base; br < block_end; ++br) {
            for (int c = 0; c < cols; ++c) {
                int left = (c > 0) ? (c - 1) : c;
                int right = (c + 1 < cols) ? (c + 1) : c;
                float neighborhood =
                    src[br * cols + left] +
                    src[br * cols + c] +
                    src[br * cols + right];
                dst[br * cols + c] += neighborhood / (float)(i + 1);
            }
        }

        int start_mul = last_limit / i;
        if (last_limit % i != 0) {
            ++start_mul;
        }
        if (start_mul < 2) {
            start_mul = 2;
        }

        for (int m = start_mul;; ++m) {
            long long composite = (long long)i * (long long)m;
            if (composite >= rows) {
                break;
            }
            active_row[(int)composite] = 0;
        }
    }

    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_guided_block_smooth(const float *src, float *dst, int rows, int cols, int last_limit, unsigned char *active_row)
{
    if (!src || !dst || !active_row || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(rows - r));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)active_row + r, vone, vl);
        r += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        float *drow = dst + r * cols;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(drow + c, vzero, vl);
            c += (int)vl;
        }
    }

    active_row[0] = 0;
    if (rows > 1) {
        active_row[1] = 0;
    }
    if (last_limit < 0) {
        last_limit = 0;
    }

    int chosen = 0;
    for (int i = 2; i < rows; ++i) {
        if (!active_row[i]) {
            continue;
        }
        ++chosen;

        int block_base = (i / 4) * 4;
        int block_end = block_base + 4;
        if (block_end > rows) {
            block_end = rows;
        }

        float inv = 1.0f / (float)(i + 1);

        for (int br = block_base; br < block_end; ++br) {
            int row_off = br * cols;

            if (cols == 1) {
                float v = src[row_off];
                dst[row_off] += (v + v + v) * inv;
                continue;
            }

            {
                int c = 0;
                int left = 0;
                int right = 1;
                float neighborhood = src[row_off + left] + src[row_off + c] + src[row_off + right];
                dst[row_off + c] += neighborhood * inv;
            }

            int c = 1;
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                const float *p_left = src + row_off + c - 1;
                const float *p_center = src + row_off + c;
                const float *p_right = src + row_off + c + 1;
                float *p_dst = dst + row_off + c;

                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(p_left, vl);
                vfloat32m1_t v_center = __riscv_vle32_v_f32m1(p_center, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(p_right, vl);

                vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_left, v_center, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);
                vfloat32m1_t v_scaled = __riscv_vfmul_vf_f32m1(v_sum, inv, vl);

                vfloat32m1_t v_old = __riscv_vle32_v_f32m1(p_dst, vl);
                vfloat32m1_t v_new = __riscv_vfadd_vv_f32m1(v_old, v_scaled, vl);
                __riscv_vse32_v_f32m1(p_dst, v_new, vl);

                c += (int)vl;
            }

            {
                int c_last = cols - 1;
                int left = cols - 2;
                int right = cols - 1;
                float neighborhood = src[row_off + left] + src[row_off + c_last] + src[row_off + right];
                dst[row_off + c_last] += neighborhood * inv;
            }
        }

        int start_mul = last_limit / i;
        if (last_limit % i != 0) {
            ++start_mul;
        }
        if (start_mul < 2) {
            start_mul = 2;
        }

        for (int m = start_mul;; ++m) {
            long long composite = (long long)i * (long long)m;
            if (composite >= rows) {
                break;
            }
            active_row[(int)composite] = 0;
        }
    }

    return chosen;
}
