/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6490
 * Dataset record id: teacher::codenet_18e2bc1b9ef51532_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18e2bc1b9ef51532_variant_a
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
long long reduce_strided_by_digits(const int *src, int n, int stride, int pivot, long long *bins, int bins_len) {
    if (src == 0 || bins == 0 || n <= 0 || stride <= 0 || bins_len <= 0) {
        return 0;
    }

    int bi = 0;
    while (bi < bins_len) {
        bins[bi] = 0;
        bi++;
    }

    int i = 0;
    long long total = 0;
    while (i < n) {
        int v = *(src + i * stride);
        long long mag = (long long)v;
        if (mag < 0) {
            mag = -mag;
        }

        int digits = 1;
        long long scale = 10;
        while (mag / scale > 0) {
            digits++;
            scale *= 10;
        }

        if (digits >= bins_len) {
            digits = bins_len - 1;
        }

        if (v >= pivot) {
            bins[digits] += (long long)v;
            total += (long long)v;
        } else {
            long long penalty = (long long)(pivot - v);
            bins[digits] -= penalty;
            total -= penalty;
        }

        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_by_digits(const int *src, int n, int stride, int pivot, long long *bins, int bins_len)
{
    if (src == 0 || bins == 0 || n <= 0 || stride <= 0 || bins_len <= 0) {
        return 0;
    }

    int bi = 0;
    while (bi < bins_len) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(bins_len - bi));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(bins + bi), vz, vl);
        bi += (int)vl;
    }

    const ptrdiff_t src_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t n_u = (size_t)n;
    const int max_digit = bins_len - 1;

    size_t vlmax = __riscv_vsetvl_e64m1(n_u);
    vint64m1_t vacc_total = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin0 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin1 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin2 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin3 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin4 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin5 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin6 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin7 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin8 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin9 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc_bin10 = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (size_t i = 0; i < n_u; ) {
        size_t vl = __riscv_vsetvl_e64m1(n_u - i);

        const int32_t *base_ptr = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32mf2_t vv32 = __riscv_vlse32_v_i32mf2(base_ptr, src_byte_stride, vl);
        vint64m1_t vv = __riscv_vsext_vf2_i64m1(vv32, vl);

        vbool64_t m_lt_pivot = __riscv_vmslt_vx_i64m1_b64(vv, (long long)pivot, vl);
        vint64m1_t vcontrib = vv;
        vcontrib = __riscv_vadd_vx_i64m1_m(m_lt_pivot, vcontrib, -(long long)pivot, vl);
        vacc_total = __riscv_vadd_vv_i64m1(vacc_total, vcontrib, vl);

        vint64m1_t vsign = __riscv_vsra_vx_i64m1(vv, 63, vl);
        vint64m1_t vabs = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(vv, vsign, vl), vsign, vl);

        vint64m1_t vdigits = __riscv_vmv_v_x_i64m1(1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 9, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 99, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 999, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 9999, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 99999, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 999999, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 9999999, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 99999999, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(vabs, 999999999, vl), vdigits, 1, vl);

        vdigits = __riscv_vmin_vx_i64m1(vdigits, (long long)max_digit, vl);

        vacc_bin0 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 0, vl), vacc_bin0, vcontrib, vl);
        vacc_bin1 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 1, vl), vacc_bin1, vcontrib, vl);
        vacc_bin2 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 2, vl), vacc_bin2, vcontrib, vl);
        vacc_bin3 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 3, vl), vacc_bin3, vcontrib, vl);
        vacc_bin4 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 4, vl), vacc_bin4, vcontrib, vl);
        vacc_bin5 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 5, vl), vacc_bin5, vcontrib, vl);
        vacc_bin6 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 6, vl), vacc_bin6, vcontrib, vl);
        vacc_bin7 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 7, vl), vacc_bin7, vcontrib, vl);
        vacc_bin8 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 8, vl), vacc_bin8, vcontrib, vl);
        vacc_bin9 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 9, vl), vacc_bin9, vcontrib, vl);
        vacc_bin10 = __riscv_vadd_vv_i64m1_m(__riscv_vmseq_vx_i64m1_b64(vdigits, 10, vl), vacc_bin10, vcontrib, vl);

        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_total, vzero, vlmax));

    int limit = max_digit;
    if (limit > 10) {
        limit = 10;
    }
    if (limit >= 0) {
        bins[0] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin0, vzero, vlmax));
    }
    if (limit >= 1) {
        bins[1] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin1, vzero, vlmax));
    }
    if (limit >= 2) {
        bins[2] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin2, vzero, vlmax));
    }
    if (limit >= 3) {
        bins[3] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin3, vzero, vlmax));
    }
    if (limit >= 4) {
        bins[4] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin4, vzero, vlmax));
    }
    if (limit >= 5) {
        bins[5] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin5, vzero, vlmax));
    }
    if (limit >= 6) {
        bins[6] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin6, vzero, vlmax));
    }
    if (limit >= 7) {
        bins[7] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin7, vzero, vlmax));
    }
    if (limit >= 8) {
        bins[8] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin8, vzero, vlmax));
    }
    if (limit >= 9) {
        bins[9] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin9, vzero, vlmax));
    }
    if (limit >= 10) {
        bins[10] = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vacc_bin10, vzero, vlmax));
    }

    return total;
}
