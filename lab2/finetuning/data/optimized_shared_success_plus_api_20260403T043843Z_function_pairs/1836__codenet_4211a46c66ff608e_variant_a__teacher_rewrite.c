/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1836
 * Dataset record id: teacher::codenet_4211a46c66ff608e_variant_a::grounded_direct_v1
 * sample_id: codenet_4211a46c66ff608e_variant_a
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
int reduce_strided_powered_floor(const int *src, int count, int stride, int base, int exponent, int floor_value)
{
    if (src == 0 || count <= 0 || stride <= 0 || exponent < 0) {
        return 0;
    }

    const long long i32_max = 2147483647LL;
    const long long i32_min = -2147483647LL - 1LL;

    long long weight = 1;
    for (int i = 0; i < exponent; ++i) {
        long long next = weight * (long long)base;
        if (next > i32_max) {
            weight = i32_max;
            break;
        }
        if (next < i32_min) {
            weight = i32_min;
            break;
        }
        weight = next;
    }

    long long sum = 0;
    for (int i = 0; i < count; ++i) {
        long long v = (long long)src[i * stride] * weight;
        if (v < (long long)floor_value) {
            v = floor_value;
        }
        sum += v;
    }

    if (sum > i32_max) {
        return (int)i32_max;
    }
    if (sum < i32_min) {
        return (int)i32_min;
    }
    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_powered_floor(const int *src, int count, int stride, int base, int exponent, int floor_value)
{
    if (src == 0 || count <= 0 || stride <= 0 || exponent < 0) {
        return 0;
    }

    const long long i32_max = 2147483647LL;
    const long long i32_min = -2147483647LL - 1LL;

    long long weight = 1;
    for (int i = 0; i < exponent; ++i) {
        long long next = weight * (long long)base;
        if (next > i32_max) {
            weight = i32_max;
            break;
        }
        if (next < i32_min) {
            weight = i32_min;
            break;
        }
        weight = next;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0LL, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *ptr = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)ptr, byte_stride, vl);
        vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vs, (long)weight, vl);
        vint64m2_t vclamp = __riscv_vmax_vx_i64m2(vprod, (long long)floor_value, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vclamp, vl);

        i += (int)vl;
    }

    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0LL, vlmax), vlmax);
    long long sum = __riscv_vmv_x_s_i64m1_i64(vred);

    if (sum > i32_max) {
        return (int)i32_max;
    }
    if (sum < i32_min) {
        return (int)i32_min;
    }
    return (int)sum;
}
