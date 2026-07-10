/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4710
 * Dataset record id: teacher::codenet_b6a0f8f31f23af76_variant_b::grounded_direct_v1
 * sample_id: codenet_b6a0f8f31f23af76_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int sieve_guided_stencil(const int *src, int rows, int cols, int *dst, unsigned char *mask) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    if (total <= 0) {
        return 0;
    }

    for (int idx = 0; idx < total; ++idx) {
        mask[idx] = 1;
        dst[idx] = src[idx];
    }

    mask[0] = 0;
    if (total > 1) {
        mask[1] = 0;
    }

    for (int step = 2; step <= (total - 1) / step; ++step) {
        if (mask[step]) {
            for (int idx = step * step; idx < total; idx += step) {
                mask[idx] = 0;
            }
        }
    }

    int updated = 0;
    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = row_base + c;
            if (mask[idx]) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nbase = (r + dr) * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        sum += src[nbase + c + dc];
                    }
                }
                dst[idx] = sum;
                ++updated;
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_guided_stencil(const int *src, int rows, int cols, int *dst, unsigned char *mask)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    if (total <= 0) {
        return 0;
    }

    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - idx));
        vint32m4_t vsrc = __riscv_vle32_v_i32m4((const int32_t *)(src + idx), vl);
        __riscv_vse32_v_i32m4((int32_t *)(dst + idx), vsrc, vl);

        vuint8m1_t vones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(mask + idx), vones, vl);

        idx += (int)vl;
    }

    mask[0] = 0;
    if (total > 1) {
        mask[1] = 0;
    }

    for (int step = 2; step <= (total - 1) / step; ++step) {
        if (mask[step]) {
            for (int idx = step * step; idx < total; idx += step) {
                mask[idx] = 0;
            }
        }
    }

    int updated = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        int c = 1;
        int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(end - c));
            int idx = row_base + c;

            vuint8m1_t vmask = __riscv_vle8_v_u8m1((const uint8_t *)(mask + idx), vl);
            vbool8_t active = __riscv_vmsne_vx_u8m1_b8(vmask, (uint8_t)0, vl);
            unsigned long pop = __riscv_vcpop_m_b8(active, vl);
            if (pop != 0) {
                const int *top = src + (r - 1) * cols + (c - 1);
                const int *mid = src + r * cols + (c - 1);
                const int *bot = src + (r + 1) * cols + (c - 1);

                vint32m4_t t0 = __riscv_vle32_v_i32m4((const int32_t *)(top), vl);
                vint32m4_t t1 = __riscv_vle32_v_i32m4((const int32_t *)(top + 1), vl);
                vint32m4_t t2 = __riscv_vle32_v_i32m4((const int32_t *)(top + 2), vl);

                vint32m4_t m0 = __riscv_vle32_v_i32m4((const int32_t *)(mid), vl);
                vint32m4_t m1 = __riscv_vle32_v_i32m4((const int32_t *)(mid + 1), vl);
                vint32m4_t m2 = __riscv_vle32_v_i32m4((const int32_t *)(mid + 2), vl);

                vint32m4_t b0 = __riscv_vle32_v_i32m4((const int32_t *)(bot), vl);
                vint32m4_t b1 = __riscv_vle32_v_i32m4((const int32_t *)(bot + 1), vl);
                vint32m4_t b2 = __riscv_vle32_v_i32m4((const int32_t *)(bot + 2), vl);

                vint32m4_t s = __riscv_vadd_vv_i32m4(t0, t1, vl);
                s = __riscv_vadd_vv_i32m4(s, t2, vl);
                s = __riscv_vadd_vv_i32m4(s, m0, vl);
                s = __riscv_vadd_vv_i32m4(s, m1, vl);
                s = __riscv_vadd_vv_i32m4(s, m2, vl);
                s = __riscv_vadd_vv_i32m4(s, b0, vl);
                s = __riscv_vadd_vv_i32m4(s, b1, vl);
                s = __riscv_vadd_vv_i32m4(s, b2, vl);

                __riscv_vse32_v_i32m4_m(active, (int32_t *)(dst + idx), s, vl);
                updated += (int)pop;
            }

            c += (int)vl;
        }
    }

    return updated;
}
