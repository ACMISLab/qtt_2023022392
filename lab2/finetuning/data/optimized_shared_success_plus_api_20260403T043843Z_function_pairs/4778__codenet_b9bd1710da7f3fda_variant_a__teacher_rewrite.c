/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4778
 * Dataset record id: teacher::codenet_b9bd1710da7f3fda_variant_a::grounded_direct_v1
 * sample_id: codenet_b9bd1710da7f3fda_variant_a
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
long long partition_by_magnitude_stride(const int *src, int n, int stride, int threshold, int *dst, int *selected_count) {
    if (src == 0 || dst == 0 || selected_count == 0 || n <= 0 || stride <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0;
    }

    int front = 0;
    int back = n - 1;
    long long score = 0;

    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];
        long long mag = (v < 0) ? -(long long)v : (long long)v;

        if (mag >= (long long)threshold) {
            dst[front] = v;
            score += mag * (long long)(i + 1);
            ++front;
        } else {
            dst[back] = v;
            score -= mag;
            --back;
        }
    }

    *selected_count = front;
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long partition_by_magnitude_stride(const int *src, int n, int stride, int threshold, int *dst, int *selected_count)
{
    if (src == 0 || dst == 0 || selected_count == 0 || n <= 0 || stride <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0;
    }

    int front = 0;
    int back = n - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t acc_sel = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t acc_non = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    if (threshold <= 0) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t v = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), v, vl);

            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
            vint64m2_t mag = __riscv_vmerge_vvm_i64m2(v64, vneg, m_neg, vl);

            vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid_u32);
            vint64m2_t vid64 = __riscv_vsext_vf2_i64m2(vid_i32, vl);
            vint64m2_t idxp1 = __riscv_vadd_vx_i64m2(vid64, (int64_t)(i + 1), vl);

            vint64m2_t contrib = __riscv_vmul_vv_i64m2(mag, idxp1, vl);
            acc_sel = __riscv_vadd_vv_i64m2(acc_sel, contrib, vl);

            i += (int)vl;
        }

        *selected_count = n;

        size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
        vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vl1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(acc_sel, vacc0, vlmax);

        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vsum, vl1);
        return (long long)tmp[0];
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t mag = __riscv_vmerge_vvm_i64m2(v64, vneg, m_neg, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i64m2_b32(mag, (int64_t)threshold, vl);
        vbool32_t m_sel = __riscv_vmnot_m_b32(m_lt, vl);

        size_t count_sel = __riscv_vcpop_m_b32(m_sel, vl);
        size_t count_non = vl - count_sel;

        if (count_sel != 0) {
            vint32m1_t v_sel = __riscv_vcompress_vm_i32m1(v, m_sel, vl);
            size_t vl_sel = __riscv_vsetvl_e32m1(count_sel);
            __riscv_vse32_v_i32m1((int32_t *)(dst + front), v_sel, vl_sel);
            front += (int)count_sel;
        }

        if (count_non != 0) {
            vint32m1_t v_non = __riscv_vcompress_vm_i32m1(v, m_lt, vl);
            size_t vl_non = __riscv_vsetvl_e32m1(count_non);
            __riscv_vsse32_v_i32m1((int32_t *)(dst + back), neg_stride, v_non, vl_non);
            back -= (int)count_non;
        }

        vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid_u32);
        vint64m2_t vid64 = __riscv_vsext_vf2_i64m2(vid_i32, vl);
        vint64m2_t idxp1 = __riscv_vadd_vx_i64m2(vid64, (int64_t)(i + 1), vl);

        vint64m2_t contrib = __riscv_vmul_vv_i64m2(mag, idxp1, vl);
        vint64m2_t contrib_sel = __riscv_vmerge_vvm_i64m2(vzero64, contrib, m_sel, vl);
        vint64m2_t mag_non = __riscv_vmerge_vvm_i64m2(vzero64, mag, m_lt, vl);

        acc_sel = __riscv_vadd_vv_i64m2(acc_sel, contrib_sel, vl);
        acc_non = __riscv_vadd_vv_i64m2(acc_non, mag_non, vl);

        i += (int)vl;
    }

    *selected_count = front;

    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t sum_sel = __riscv_vredsum_vs_i64m2_i64m1(acc_sel, vacc0, vlmax);
    vint64m1_t sum_non = __riscv_vredsum_vs_i64m2_i64m1(acc_non, vacc0, vlmax);

    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, sum_sel, vl1);
    int64_t sel_sum = tmp[0];
    __riscv_vse64_v_i64m1(tmp, sum_non, vl1);
    int64_t non_sum = tmp[0];

    return (long long)(sel_sum - non_sum);
}
