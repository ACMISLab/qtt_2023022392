/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2334
 * Dataset record id: teacher::codenet_54c6486cef0fbeb7_variant_a::grounded_direct_v1
 * sample_id: codenet_54c6486cef0fbeb7_variant_a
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
int adaptive_stride_threshold_reduce(const int *data, int length, int stride,
                                    int start_threshold, int min_threshold,
                                    int divisor, long long *out_sum)
{
    int threshold = start_threshold;
    int found = 0;
    long long sum = 0;

    if (out_sum != 0) {
        *out_sum = 0;
    }
    if (data == 0 || length <= 0 || stride <= 0) {
        return min_threshold;
    }
    if (divisor <= 1) {
        divisor = 2;
    }
    if (threshold < min_threshold) {
        threshold = min_threshold;
    }

    while (threshold > min_threshold && found == 0) {
        int i = 0;
        int hits = 0;
        int half = threshold / 2;
        sum = 0;

        while (i < length) {
            int v = *(data + i);
            if (v >= threshold) {
                sum += (long long)v;
                hits++;
            } else if (v > half) {
                sum += (long long)(v - half);
            }
            i += stride;
        }

        if (hits > 0) {
            found = 1;
        } else {
            threshold /= divisor;
            if (threshold < min_threshold) {
                threshold = min_threshold;
            }
        }
    }

    if (found == 0) {
        int i = 0;
        sum = 0;
        while (i < length) {
            int v = *(data + i);
            if (v >= min_threshold) {
                sum += (long long)v;
            }
            i += stride;
        }
        threshold = min_threshold;
    }

    if (out_sum != 0) {
        *out_sum = sum;
    }
    return threshold;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adaptive_stride_threshold_reduce(const int *data, int length, int stride, int start_threshold, int min_threshold, int divisor, long long *out_sum)
{
    int threshold = start_threshold;
    int found = 0;
    long long sum = 0;

    if (out_sum != 0) {
        *out_sum = 0;
    }
    if (data == 0 || length <= 0 || stride <= 0) {
        return min_threshold;
    }
    if (divisor <= 1) {
        divisor = 2;
    }
    if (threshold < min_threshold) {
        threshold = min_threshold;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int count = 1 + (length - 1) / stride;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);

    while (threshold > min_threshold && found == 0) {
        const int half = threshold / 2;
        const int *p = data;
        int remaining = count;

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);

            vbool32_t m_lt_th = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
            vbool32_t m_ge_th = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);
            vbool32_t m_le_half = __riscv_vmsle_vx_i32m1_b32(v, half, vl);

            vint32m1_t v_minus_half = __riscv_vsub_vx_i32m1(v, half, vl);

            vint32m1_t contrib_ge = __riscv_vmerge_vxm_i32m1(v, 0, m_lt_th, vl);
            vint32m1_t mid = __riscv_vmerge_vxm_i32m1(v_minus_half, 0, m_le_half, vl);
            mid = __riscv_vmerge_vxm_i32m1(mid, 0, m_ge_th, vl);
            vint32m1_t contrib = __riscv_vadd_vv_i32m1(contrib_ge, mid, vl);

            vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vl);

            vint32m1_t ones = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_ge_th, vl);
            vhits = __riscv_vadd_vv_i32m1(vhits, ones, vl);

            p += (ptrdiff_t)vl * (ptrdiff_t)stride;
            remaining -= (int)vl;
        }

        vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red64 = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
        long sum64 = 0;
        __riscv_vse64_v_i64m1(&sum64, red64, __riscv_vsetvl_e64m1(1));
        sum = (long long)sum64;

        vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red32 = __riscv_vredsum_vs_i32m1_i32m1(vhits, z32, vlmax);
        int32_t hits32 = 0;
        __riscv_vse32_v_i32m1(&hits32, red32, 1);

        if ((int)hits32 > 0) {
            found = 1;
        } else {
            threshold /= divisor;
            if (threshold < min_threshold) {
                threshold = min_threshold;
            }
        }
    }

    if (found == 0) {
        const int *p = data;
        int remaining = count;

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vbool32_t m_lt_min = __riscv_vmslt_vx_i32m1_b32(v, min_threshold, vl);
            vint32m1_t selected = __riscv_vmerge_vxm_i32m1(v, 0, m_lt_min, vl);

            vint64m2_t selected64 = __riscv_vsext_vf2_i64m2(selected, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, selected64, vl);

            p += (ptrdiff_t)vl * (ptrdiff_t)stride;
            remaining -= (int)vl;
        }

        vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red64 = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
        long sum64 = 0;
        __riscv_vse64_v_i64m1(&sum64, red64, __riscv_vsetvl_e64m1(1));
        sum = (long long)sum64;

        threshold = min_threshold;
    }

    if (out_sum != 0) {
        *out_sum = sum;
    }
    return threshold;
}
