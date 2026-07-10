/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2801
 * Dataset record id: teacher::codenet_670a61f11fd8f719_variant_a::grounded_direct_v1
 * sample_id: codenet_670a61f11fd8f719_variant_a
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
int update_strided_prefix_stats(const int *data, int n, int stride, int trigger, int *event_prefix, long long *sum_prefix) {
    if (data == 0 || event_prefix == 0 || sum_prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int events = 0;
    long long weighted_sum = 0;

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if (v >= trigger) {
            events++;
            weighted_sum += (long long)v;
        } else if (v <= -trigger) {
            weighted_sum -= (long long)v;
        }

        event_prefix[i] = events;
        sum_prefix[i] = weighted_sum;
    }

    return events;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_prefix_stats(const int *data, int n, int stride, int trigger, int *event_prefix, long long *sum_prefix)
{
    if (data == 0 || event_prefix == 0 || sum_prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int events = 0;
    long long weighted_sum = 0;
    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int neg_trigger = -trigger;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vdata = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_event = __riscv_vmsge_vx_i32m1_b32(vdata, trigger, vl);
        vbool32_t m_neg_raw = __riscv_vmsle_vx_i32m1_b32(vdata, neg_trigger, vl);
        vbool32_t m_neg = __riscv_vmand_mm_b32(m_neg_raw, __riscv_vmnot_m_b32(m_event, vl), vl);

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vdelta_e = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_event, vl);

        vint32m1_t vprefix_e = vdelta_e;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero32, vprefix_e, off, vl);
            vprefix_e = __riscv_vadd_vv_i32m1(vprefix_e, vshift, vl);
        }

        vint32m1_t vbase_e = __riscv_vmv_v_x_i32m1(events, vl);
        vint32m1_t vout_e = __riscv_vadd_vv_i32m1(vprefix_e, vbase_e, vl);
        __riscv_vse32_v_i32m1((int32_t *)(event_prefix + i), vout_e, vl);

        vint64m2_t vdata64 = __riscv_vwadd_vx_i64m2(vdata, 0, vl);
        vint64m2_t vneg64 = __riscv_vneg_v_i64m2(vdata64, vl);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vdelta_s = __riscv_vmerge_vvm_i64m2(vzero64, vdata64, m_event, vl);
        vdelta_s = __riscv_vmerge_vvm_i64m2(vdelta_s, vneg64, m_neg, vl);

        vint64m2_t vprefix_s = vdelta_s;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint64m2_t vshift = __riscv_vslideup_vx_i64m2(vzero64, vprefix_s, off, vl);
            vprefix_s = __riscv_vadd_vv_i64m2(vprefix_s, vshift, vl);
        }

        vint64m2_t vbase_s = __riscv_vmv_v_x_i64m2((int64_t)weighted_sum, vl);
        vint64m2_t vout_s = __riscv_vadd_vv_i64m2(vprefix_s, vbase_s, vl);
        __riscv_vse64_v_i64m2((int64_t *)(void *)(sum_prefix + i), vout_s, vl);

        events = event_prefix[i + (int)vl - 1];
        weighted_sum = sum_prefix[i + (int)vl - 1];
        i += (int)vl;
    }

    return events;
}
