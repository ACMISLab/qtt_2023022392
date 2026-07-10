/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5778
 * Dataset record id: teacher::codenet_efe0d3f73f1ad7cf_simple_seed::grounded_direct_v1
 * sample_id: codenet_efe0d3f73f1ad7cf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int prepare_simple_seed(int h, int w, const int *feld, int *temp, int *wide_black, int *wide_white) {
    int stride = w + 1;
    int total = (h + 1) * stride;
    int bit_mask_or = 0;
    for (int idx = 0; idx < total; ++idx) {
        int y = idx / stride;
        int x = idx % stride;
        if (y == 0) {
            wide_black[x] = 0;
            wide_white[x] = 0;
        } else if (x > 0) {
            temp[y * stride + x] = feld[y * stride + x];
        }
        if (x == 0) {
            int b = 1 << y;
            bit_mask_or |= b;
        }
    }
    return bit_mask_or;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prepare_simple_seed(int h, int w, const int *feld, int *temp, int *wide_black, int *wide_white)
{
    int stride = w + 1;
    int total = (h + 1) * stride;
    int bit_mask_or = 0;

    if (total <= 0) {
        return 0;
    }

    if (stride <= 0) {
        for (int idx = 0; idx < total; ++idx) {
            int y = idx / stride;
            int x = idx % stride;
            if (y == 0) {
                wide_black[x] = 0;
                wide_white[x] = 0;
            } else if (x > 0) {
                temp[y * stride + x] = feld[y * stride + x];
            }
            if (x == 0) {
                int b = 1 << y;
                bit_mask_or |= b;
            }
        }
        return bit_mask_or;
    }

    {
        int x = 0;
        while (x < stride) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - x));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(wide_black + x), vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(wide_white + x), vz, vl);
            x += (int)vl;
        }
    }

    if (stride > 1) {
        int count = stride - 1;
        for (int y = 1; y <= h; ++y) {
            int base = y * stride + 1;
            int x = 0;
            while (x < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - x));
                const int32_t *src = (const int32_t *)(feld + base + x);
                int32_t *dst = (int32_t *)(temp + base + x);
                vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
                __riscv_vse32_v_i32m1(dst, v, vl);
                x += (int)vl;
            }
        }
    }

    for (int y = 0; y <= h; ++y) {
        int b = 1 << y;
        bit_mask_or |= b;
    }

    return bit_mask_or;
}
