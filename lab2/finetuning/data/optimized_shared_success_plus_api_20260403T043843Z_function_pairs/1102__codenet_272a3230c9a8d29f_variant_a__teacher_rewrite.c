/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1102
 * Dataset record id: teacher::codenet_272a3230c9a8d29f_variant_a::grounded_direct_v1
 * sample_id: codenet_272a3230c9a8d29f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int scalar_compand_stride_accumulate(const unsigned char *codes, int *dst, int len, int stride, int gate, int *peak_abs)
{
    if (!codes || !dst || len <= 0 || stride <= 0) {
        if (peak_abs) {
            *peak_abs = 0;
        }
        return 0;
    }

    for (int i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)(codes[i] ^ 0x5A);
        int sign = (c & 0x80) ? -1 : 1;
        int band = (c >> 5) & 0x03;
        int mant = c & 0x1F;

        int v = ((mant << 3) + 6) << band;
        if (mant & 1) {
            v += band + 1;
        }
        dst[i * stride] = sign * v;
    }

    for (int i = 1; i < len; ++i) {
        int idx = i * stride;
        int prev = (i - 1) * stride;
        int cur = dst[idx];
        int pre = dst[prev];

        if ((cur < 0 && pre > 0) || (cur > 0 && pre < 0)) {
            dst[idx] = (2 * cur + pre) / 3;
        } else {
            int diff = cur - pre;
            if (diff > gate || diff < -gate) {
                dst[idx] = cur - diff / 4;
            }
        }
    }

    int total = 0;
    int peak = 0;
    for (int i = 0; i < len; ++i) {
        int x = dst[i * stride];
        int a = x < 0 ? -x : x;
        total += a;
        if (a > peak) {
            peak = a;
        }
    }

    if (peak_abs) {
        *peak_abs = peak;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scalar_compand_stride_accumulate(const unsigned char *codes, int *dst, int len, int stride, int gate, int *peak_abs)
{
    if (!codes || !dst || len <= 0 || stride <= 0) {
        if (peak_abs) {
            *peak_abs = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)(codes[i] ^ 0x5A);
        int sign = (c & 0x80) ? -1 : 1;
        int band = (c >> 5) & 0x03;
        int mant = c & 0x1F;

        int v = ((mant << 3) + 6) << band;
        if (mant & 1) {
            v += band + 1;
        }
        dst[i * stride] = sign * v;
    }

    for (int i = 1; i < len; ++i) {
        int idx = i * stride;
        int prev = (i - 1) * stride;
        int cur = dst[idx];
        int pre = dst[prev];

        if ((cur < 0 && pre > 0) || (cur > 0 && pre < 0)) {
            dst[idx] = (2 * cur + pre) / 3;
        } else {
            int diff = cur - pre;
            if (diff > gate || diff < -gate) {
                dst[idx] = cur - diff / 4;
            }
        }
    }

    int total = 0;
    int peak = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1(
            (const int32_t *)(dst + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vx, 31, vl);
        vint32m1_t vxored = __riscv_vxor_vv_i32m1(vx, vsign, vl);
        vint32m1_t va = __riscv_vsub_vv_i32m1(vxored, vsign, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, va, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, va, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    vint32m1_t vmax_red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vlmax);

    int32_t sum_scalar = 0;
    int32_t max_scalar = 0;
    __riscv_vse32_v_i32m1(&sum_scalar, vsum_red, 1);
    __riscv_vse32_v_i32m1(&max_scalar, vmax_red, 1);
    total = (int)sum_scalar;
    peak = (int)max_scalar;

    if (peak_abs) {
        *peak_abs = peak;
    }
    return total;
}
