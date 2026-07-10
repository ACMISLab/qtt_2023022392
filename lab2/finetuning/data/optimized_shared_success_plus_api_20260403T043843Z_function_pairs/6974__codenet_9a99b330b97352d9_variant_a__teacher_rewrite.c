/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6974
 * Dataset record id: teacher::codenet_9a99b330b97352d9_variant_a::grounded_direct_v1
 * sample_id: codenet_9a99b330b97352d9_variant_a
 * split: val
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
int strided_decimal_reduce(const int *data, int length, int stride, int *accum, int accum_len, int threshold)
{
    int trigger_count = 0;
    int total = 0;

    if (data == 0 || accum == 0 || length <= 0 || stride <= 0 || accum_len <= 0) {
        return 0;
    }

    for (int i = 0; i < accum_len; ++i) {
        accum[i] = 0;
    }

    for (int idx = 0; idx < length; idx += stride) {
        long long num = data[idx];
        long long scale = 10;
        int layer = 0;

        if (num < 0) {
            num = -num;
        }

        while (num != 0 && layer < accum_len && scale <= 10000000000LL) {
            long long diff = num % scale;
            int digit = (int)(diff / (scale / 10));

            accum[layer] += digit;
            if (digit >= threshold) {
                trigger_count++;
            } else if (digit == 0 && idx + layer < length) {
                accum[layer] += (data[idx + layer] > 0) ? 1 : 0;
            }

            num -= diff;
            scale *= 10;
            layer++;
        }
    }

    for (int i = 0; i < accum_len; ++i) {
        if (accum[i] > 0) {
            total += accum[i];
        }
    }

    return total + trigger_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_decimal_reduce(const int *data, int length, int stride, int *accum, int accum_len, int threshold)
{
    int trigger_count = 0;

    if (data == 0 || accum == 0 || length <= 0 || stride <= 0 || accum_len <= 0) {
        return 0;
    }

    for (int i = 0; i < accum_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(accum_len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + i, vzero, vl);
        i += (int)vl;
    }

    for (int idx = 0; idx < length; idx += stride) {
        long long num = data[idx];
        long long scale = 10;
        int layer = 0;

        if (num < 0) {
            num = -num;
        }

        while (num != 0 && layer < accum_len && scale <= 10000000000LL) {
            long long diff = num % scale;
            int digit = (int)(diff / (scale / 10));

            accum[layer] += digit;
            if (digit >= threshold) {
                trigger_count++;
            } else if (digit == 0 && idx + layer < length) {
                accum[layer] += (data[idx + layer] > 0) ? 1 : 0;
            }

            num -= diff;
            scale *= 10;
            layer++;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= accum_len; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(accum + i, vlmax);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(mpos, vlmax), vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    int total = 0;
    if (vlmax != 0) {
        vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&total, vsum, 1);
    }

    for (; i < accum_len; ++i) {
        if (accum[i] > 0) {
            total += accum[i];
        }
    }

    return total + trigger_count;
}
