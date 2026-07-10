/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1523
 * Dataset record id: teacher::codenet_3677440a84adb497_variant_a::grounded_direct_v1
 * sample_id: codenet_3677440a84adb497_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int count_values_with_min_digits_stride(const int *arr, int n, int stride, int min_digits)
{
    int i = 0;
    int count = 0;
    if (arr == 0 || n <= 0 || stride <= 0 || min_digits <= 0) {
        return 0;
    }
    while (i < n) {
        long long x = arr[i];
        int digit = 0;
        if (x < 0) {
            x = -x;
        }
        if (x == 0) {
            digit = 1;
        } else {
            while (x != 0) {
                x = x / 10;
                digit++;
            }
        }
        if (digit >= min_digits) {
            count++;
        }
        i += stride;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_values_with_min_digits_stride(const int *arr, int n, int stride, int min_digits)
{
    if (arr == 0 || n <= 0 || stride <= 0 || min_digits <= 0) {
        return 0;
    }

    long long nn = (long long)n;
    long long ss = (long long)stride;
    int total = (int)((nn + ss - 1) / ss);

    if (min_digits <= 1) {
        return total;
    }
    if (min_digits > 10) {
        return 0;
    }

    static const uint32_t pow10_u32[11] = {
        1u,
        10u,
        100u,
        1000u,
        10000u,
        100000u,
        1000000u,
        10000000u,
        100000000u,
        1000000000u,
        0u,
    };
    uint32_t threshold = pow10_u32[min_digits - 1];

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        const int32_t *base = (const int32_t *)(arr + (long long)idx * (long long)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
        vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
        vuint32m1_t vabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);
        vbool32_t mdig = __riscv_vmsgeu_vx_u32m1_b32(vabs, threshold, vl);
        vacc = __riscv_vadd_vx_u32m1_m(mdig, vacc, 1u, vl);

        idx += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t sum = __riscv_vmv_x_s_u32m1_u32(vsum);
    return (int)sum;
}
