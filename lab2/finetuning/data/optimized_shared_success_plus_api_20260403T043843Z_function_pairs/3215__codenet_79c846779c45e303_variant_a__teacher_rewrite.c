/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3215
 * Dataset record id: teacher::codenet_79c846779c45e303_variant_a::grounded_direct_v1
 * sample_id: codenet_79c846779c45e303_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long attenuate_multiples_strided(int n, int stride, const int *src, int *dst, unsigned char *updated) {
    if (n <= 0 || stride <= 0 || src == 0 || dst == 0 || updated == 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        int offset = i * stride;
        dst[offset] = src[offset];
        updated[i] = 0;
    }

    for (int base = 1; base <= n; ++base) {
        int base_offset = base * stride;
        int base_value = dst[base_offset];
        for (int j = base + base; j <= n; j += base) {
            int offset = j * stride;
            int delta = base_value - dst[offset];
            if (delta > 0) {
                dst[offset] += (delta > 3) ? 3 : delta;
                updated[j] = 1;
            } else if (delta < -1) {
                dst[offset] -= 1;
                updated[j] = 1;
            }
        }
    }

    long long acc = 0;
    for (int i = 1; i <= n; ++i) {
        int offset = i * stride;
        if (updated[i]) {
            acc += (long long)dst[offset];
        } else {
            acc += (long long)(src[offset] / 2);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long attenuate_multiples_strided(int n, int stride, const int *src, int *dst, unsigned char *updated)
{
    if (n <= 0 || stride <= 0 || src == 0 || dst == 0 || updated == 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 0;
    while (i <= n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n + 1 - i));
        const int *src_base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        int *dst_base = dst + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
        __riscv_vsse32_v_i32m1(dst_base, byte_stride, vsrc, vl);
        vuint8m1_t vuz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(updated + i, vuz, vl);
        i += (int)vl;
    }

    for (int base = 1; base <= n; ++base) {
        int base_offset = base * stride;
        int base_value = dst[base_offset];
        for (int j = base + base; j <= n; j += base) {
            int offset = j * stride;
            int delta = base_value - dst[offset];
            if (delta > 0) {
                dst[offset] += (delta > 3) ? 3 : delta;
                updated[j] = 1;
            } else if (delta < -1) {
                dst[offset] -= 1;
                updated[j] = 1;
            }
        }
    }

    long long acc = 0;
    for (int k = 1; k <= n; ++k) {
        int offset = k * stride;
        if (updated[k]) {
            acc += (long long)dst[offset];
        } else {
            acc += (long long)(src[offset] / 2);
        }
    }

    return acc;
}
