/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4759
 * Dataset record id: teacher::codenet_b92db1a6ddde2c25_variant_a::grounded_direct_v1
 * sample_id: codenet_b92db1a6ddde2c25_variant_a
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
long long accumulate_triplet_score(const int *data, int length, int stride, int low_cut, int high_cut) {
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (high_cut <= low_cut) {
        high_cut = low_cut + 1;
    }

    long long low_count = 0;
    long long mid_weight = 0;
    long long total_score = 0;

    for (int idx = 0; idx < length; idx += stride) {
        int value = *(data + idx);

        if (value <= low_cut) {
            low_count += 1;
        } else if (value < high_cut) {
            mid_weight += low_count * (long long)(high_cut - value);
        } else {
            total_score += mid_weight * (long long)(value - high_cut + 1);
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_triplet_score(const int *data, int length, int stride, int low_cut, int high_cut)
{
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (high_cut <= low_cut) {
        high_cut = low_cut + 1;
    }

    long long low_count = 0;
    long long mid_weight = 0;
    long long total_score = 0;

    int trip_count = (length - 1) / stride + 1;
    int processed = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *ptr = (const int32_t *)data;

    while (processed < trip_count) {
        size_t remaining = (size_t)(trip_count - processed);
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m_low = __riscv_vmsle_vx_i32m1_b32(v, low_cut, vl);
        vbool32_t m_high = __riscv_vmsge_vx_i32m1_b32(v, high_cut, vl);

        vint32m1_t vlow_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_low, vl);
        vint32m1_t vhigh_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_high, vl);

        int count_low = 0;
        int count_high = 0;
        vint32m1_t vcount_low = __riscv_vredsum_vs_i32m1_i32m1(vlow_inc, vzero, vl);
        __riscv_vse32_v_i32m1(&count_low, vcount_low, 1);
        vint32m1_t vcount_high = __riscv_vredsum_vs_i32m1_i32m1(vhigh_inc, vzero, vl);
        __riscv_vse32_v_i32m1(&count_high, vcount_high, 1);

        if ((size_t)count_low == vl) {
            low_count += (long long)vl;
        } else if ((size_t)count_high == vl) {
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, high_cut, vl);
            vdiff = __riscv_vadd_vx_i32m1(vdiff, 1, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vdiff, vzero, vl);
            int sum_w = 0;
            __riscv_vse32_v_i32m1(&sum_w, vsum, 1);
            total_score += mid_weight * (long long)sum_w;
        } else if (count_low == 0 && count_high == 0) {
            vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(v, high_cut, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vdiff, vzero, vl);
            int sum_d = 0;
            __riscv_vse32_v_i32m1(&sum_d, vsum, 1);
            mid_weight += low_count * (long long)sum_d;
        } else {
            for (size_t lane = 0; lane < vl; ++lane) {
                int value = (int)ptr[(ptrdiff_t)lane * stride];
                if (value <= low_cut) {
                    low_count += 1;
                } else if (value < high_cut) {
                    mid_weight += low_count * (long long)(high_cut - value);
                } else {
                    total_score += mid_weight * (long long)(value - high_cut + 1);
                }
            }
        }

        ptr += (ptrdiff_t)vl * stride;
        processed += (int)vl;
    }

    return total_score;
}
