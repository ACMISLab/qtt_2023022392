/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6098
 * Dataset record id: teacher::codenet_6c00eef4cd93a824_variant_a::whitelist_strict_v1
 * sample_id: codenet_6c00eef4cd93a824_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_gcd_reduction(const int *arr, int length, int stride, int threshold, int *hit_count) {
    if (arr == 0 || hit_count == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    int idx = 0;
    int g = 0;
    int count = 0;

    while (i < length) {
        int raw = arr[idx];
        int v = (raw < 0) ? -raw : raw;

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int divided = (g > v) ? g : v;
                int divisor = (g > v) ? v : g;
                while (divisor != 0) {
                    int mod = divided % divisor;
                    divided = divisor;
                    divisor = mod;
                }
                g = divided;
            }
        }

        if (g > 0 && raw > threshold && (raw % g == 0)) {
            count += 1;
        }

        i += 1;
        idx += stride;
    }

    *hit_count = count;
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_gcd_reduction(const int *arr, int length, int stride, int threshold, int *hit_count)
{
    if (arr == 0 || hit_count == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    int idx = 0;
    while (i < length) {
        if (arr[idx] != 0) {
            break;
        }
        i += 1;
        idx += stride;
    }

    if (i == length) {
        *hit_count = 0;
        return 0;
    }

    int raw0 = arr[idx];
    int g = (raw0 < 0) ? -raw0 : raw0;

    int idx_gcd = idx + stride;
    for (int j = i + 1; j < length; ++j) {
        int raw = arr[idx_gcd];
        int v = (raw < 0) ? -raw : raw;
        if (v != 0) {
            int a = g;
            int b = v;
            if (a < b) {
                int t = a;
                a = b;
                b = t;
            }
            while (b != 0) {
                int t = a % b;
                a = b;
                b = t;
            }
            g = a;
            if (g == 1) {
                break;
            }
        }
        idx_gcd += stride;
    }

    const int *base = arr + idx;
    int remaining = length - i;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
        vint32m4_t vraw = __riscv_vlse32_v_i32m4(base, byte_stride, vl);
        vbool8_t mgt = __riscv_vmsgt_vx_i32m4_b8(vraw, threshold, vl);
        vacc = __riscv_vadd_vx_u32m4_tumu(mgt, vacc, vacc, 1, vl);

        base += (ptrdiff_t)vl * (ptrdiff_t)stride;
        remaining -= (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
    uint32_t count = __riscv_vmv_x_s_u32m1_u32(vsum);

    *hit_count = (int)count;
    return g;
}
