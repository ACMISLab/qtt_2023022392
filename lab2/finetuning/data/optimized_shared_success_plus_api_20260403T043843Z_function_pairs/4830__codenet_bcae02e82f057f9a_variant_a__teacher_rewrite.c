/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4830
 * Dataset record id: teacher::codenet_bcae02e82f057f9a_variant_a::grounded_direct_v1
 * sample_id: codenet_bcae02e82f057f9a_variant_a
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
int calendar_strided_reduce(const int *months, const int *days, const int *values, int n, int leap_year, int base_weekday, int *bins, int stride) {
    int total = 0;
    if (!months || !days || !values || !bins || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int k = 0; k < n; ++k) {
        int mon = months[k];
        int day = days[k];
        int tmp = 0;

        if (mon < 1 || mon > 12 || day < 1 || day > 31) {
            continue;
        }

        for (int i = 1; i < mon; ++i) {
            if (i == 4 || i == 6 || i == 9 || i == 11) {
                tmp += 30;
            } else if (i == 2) {
                tmp += leap_year ? 29 : 28;
            } else {
                tmp += 31;
            }
        }

        int weekday = (tmp + day + base_weekday - 1) % 7;
        if (weekday < 0) {
            weekday += 7;
        }

        int idx = weekday * stride;
        int v = values[k];

        if ((day & 1) == 0) {
            bins[idx] += v;
            total += v;
        } else {
            bins[idx] -= v;
            total -= v;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calendar_strided_reduce(const int *months, const int *days, const int *values, int n, int leap_year, int base_weekday, int *bins, int stride)
{
    if (!months || !days || !values || !bins || n <= 0 || stride <= 0) {
        return 0;
    }

    const int feb_days = leap_year ? 29 : 28;
    const int base_adj = base_weekday - 1;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint64m2_t vacc_total = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w0 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w1 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w2 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w3 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w4 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w5 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_w6 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < n; k += (int)vlmax) {
        const size_t remaining = (size_t)(n - k);
        const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid_u32, (uint32_t)remaining, vlmax);

        const vint32m1_t vmon = __riscv_vle32_v_i32m1_m(active, months + k, vlmax);
        const vint32m1_t vday = __riscv_vle32_v_i32m1_m(active, days + k, vlmax);
        const vint32m1_t vval = __riscv_vle32_v_i32m1_m(active, values + k, vlmax);

        const vbool32_t m_mon_ge1 = __riscv_vmsge_vx_i32m1_b32(vmon, 1, vlmax);
        const vbool32_t m_mon_le12 = __riscv_vmsle_vx_i32m1_b32(vmon, 12, vlmax);
        const vbool32_t m_day_ge1 = __riscv_vmsge_vx_i32m1_b32(vday, 1, vlmax);
        const vbool32_t m_day_le31 = __riscv_vmsle_vx_i32m1_b32(vday, 31, vlmax);
        const vbool32_t m_valid =
            __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_mon_ge1, m_mon_le12, vlmax),
                                 __riscv_vmand_mm_b32(m_day_ge1, m_day_le31, vlmax), vlmax);
        const vbool32_t m_valid_active = __riscv_vmand_mm_b32(m_valid, active, vlmax);

        vint32m1_t vtmp = vzero32;
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 1, vlmax), vtmp, 31, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 2, vlmax), vtmp, feb_days, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 3, vlmax), vtmp, 31, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 4, vlmax), vtmp, 30, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 5, vlmax), vtmp, 31, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 6, vlmax), vtmp, 30, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 7, vlmax), vtmp, 31, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 8, vlmax), vtmp, 31, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 9, vlmax), vtmp, 30, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 10, vlmax), vtmp, 31, vlmax);
        vtmp = __riscv_vadd_vx_i32m1_m(__riscv_vmsgt_vx_i32m1_b32(vmon, 11, vlmax), vtmp, 30, vlmax);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtmp, vday, vlmax);
        vsum = __riscv_vadd_vx_i32m1(vsum, base_adj, vlmax);
        vint32m1_t vweekday = __riscv_vrem_vx_i32m1(vsum, 7, vlmax);
        vweekday = __riscv_vadd_vx_i32m1_m(__riscv_vmslt_vx_i32m1_b32(vweekday, 0, vlmax), vweekday, 7, vlmax);

        const vint32m1_t vday1 = __riscv_vand_vx_i32m1(vday, 1, vlmax);
        const vbool32_t m_day_even = __riscv_vmseq_vx_i32m1_b32(vday1, 0, vlmax);
        const vint32m1_t vneg = __riscv_vneg_v_i32m1(vval, vlmax);
        const vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(vneg, vval, m_day_even, vlmax);
        const vint64m2_t vsigned64 = __riscv_vsext_vf2_i64m2(vsigned, vlmax);

        vacc_total = __riscv_vadd_vv_i64m2_m(m_valid_active, vacc_total, vsigned64, vlmax);

        vbool32_t mw;
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 0, vlmax), vlmax);
        vacc_w0 = __riscv_vadd_vv_i64m2_m(mw, vacc_w0, vsigned64, vlmax);
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 1, vlmax), vlmax);
        vacc_w1 = __riscv_vadd_vv_i64m2_m(mw, vacc_w1, vsigned64, vlmax);
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 2, vlmax), vlmax);
        vacc_w2 = __riscv_vadd_vv_i64m2_m(mw, vacc_w2, vsigned64, vlmax);
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 3, vlmax), vlmax);
        vacc_w3 = __riscv_vadd_vv_i64m2_m(mw, vacc_w3, vsigned64, vlmax);
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 4, vlmax), vlmax);
        vacc_w4 = __riscv_vadd_vv_i64m2_m(mw, vacc_w4, vsigned64, vlmax);
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 5, vlmax), vlmax);
        vacc_w5 = __riscv_vadd_vv_i64m2_m(mw, vacc_w5, vsigned64, vlmax);
        mw = __riscv_vmand_mm_b32(m_valid_active, __riscv_vmseq_vx_i32m1_b32(vweekday, 6, vlmax), vlmax);
        vacc_w6 = __riscv_vadd_vv_i64m2_m(mw, vacc_w6, vsigned64, vlmax);
    }

    const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    const long long total_ll = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vacc_total, vzero1, vlmax));

    const long long w0 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w0, vzero1, vlmax));
    const long long w1 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w1, vzero1, vlmax));
    const long long w2 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w2, vzero1, vlmax));
    const long long w3 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w3, vzero1, vlmax));
    const long long w4 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w4, vzero1, vlmax));
    const long long w5 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w5, vzero1, vlmax));
    const long long w6 = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_w6, vzero1, vlmax));

    bins[0 * stride] += (int)w0;
    bins[1 * stride] += (int)w1;
    bins[2 * stride] += (int)w2;
    bins[3 * stride] += (int)w3;
    bins[4 * stride] += (int)w4;
    bins[5 * stride] += (int)w5;
    bins[6 * stride] += (int)w6;

    return (int)total_ll;
}
