/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5325
 * Dataset record id: teacher::codenet_d3a29305fe9bc3a0_variant_a::grounded_direct_v1
 * sample_id: codenet_d3a29305fe9bc3a0_variant_a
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
int accumulate_strided_digit_buckets(const int *arr, int length, int stride, int *bucket_sum, int bucket_count, int min_value) {
    if (arr == 0 || bucket_sum == 0 || length < 0 || stride <= 0 || bucket_count <= 0) {
        return -1;
    }

    int b = 0;
    while (b < bucket_count) {
        bucket_sum[b] = 0;
        b++;
    }

    int i = 0;
    int kept = 0;
    while (i < length) {
        int v = *(arr + i);
        unsigned int mag = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

        int digits = 1;
        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        int bucket = digits - 1;
        if (bucket >= bucket_count) {
            bucket = bucket_count - 1;
        }

        if (v >= min_value) {
            bucket_sum[bucket] += v;
            kept++;
        } else if ((i / stride) % 2 == 0) {
            bucket_sum[bucket] -= v;
        } else {
            bucket_sum[bucket] += v / 2;
        }

        i += stride;
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_digit_buckets(const int *arr, int length, int stride, int *bucket_sum, int bucket_count, int min_value)
{
    if (arr == 0 || bucket_sum == 0 || length < 0 || stride <= 0 || bucket_count <= 0) {
        return -1;
    }

    for (int b = 0; b < bucket_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_count - b));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(bucket_sum + b, vzero, vl);
        b += (int)vl;
    }

    int kept = 0;
    if (length == 0) {
        return kept;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
    const vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);

    vuint32m1_t vkept = vzero_u;

    vint32m1_t vacc0 = vzero_i;
    vint32m1_t vacc1 = vzero_i;
    vint32m1_t vacc2 = vzero_i;
    vint32m1_t vacc3 = vzero_i;
    vint32m1_t vacc4 = vzero_i;
    vint32m1_t vacc5 = vzero_i;
    vint32m1_t vacc6 = vzero_i;
    vint32m1_t vacc7 = vzero_i;
    vint32m1_t vacc8 = vzero_i;
    vint32m1_t vacc9 = vzero_i;

    const uint32_t last_bucket = (uint32_t)(bucket_count - 1);

    for (size_t idx = 0; idx < (size_t)count; idx += vl) {
        size_t remaining = (size_t)count - idx;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

        const int32_t *base_i = (const int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t vv = __riscv_vlse32_v_i32m1_m(m_valid, base_i, byte_stride, vl);
        vuint32m1_t vu = __riscv_vlse32_v_u32m1_m(m_valid, (const uint32_t *)base_i, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        vuint32m1_t vneg_u = __riscv_vsub_vv_u32m1(vzero_u, vu, vl);
        vuint32m1_t vmag = vu;
        vuint32m1_t vmag_delta = __riscv_vsub_vv_u32m1(vneg_u, vmag, vl);
        vmag = __riscv_vadd_vv_u32m1_mu(m_neg, vmag, vmag, vmag_delta, vl);

        vuint32m1_t vbucket = vzero_u;
        vbool32_t m_ge;

        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
        vbucket = __riscv_vadd_vx_u32m1_mu(m_ge, vbucket, vbucket, 1u, vl);

        vbucket = __riscv_vminu_vx_u32m1(vbucket, last_bucket, vl);

        vuint32m1_t viter = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(viter, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

        vint32m1_t vshr = __riscv_vsra_vx_i32m1(vv, 1, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vv, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_corr = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
        vint32m1_t vhalf = __riscv_vadd_vx_i32m1_mu(m_corr, vshr, vshr, 1, vl);

        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero_i, vv, vl);

        vint32m1_t vcontrib = vhalf;
        vint32m1_t veven_delta = __riscv_vsub_vv_i32m1(vneg, vcontrib, vl);
        vcontrib = __riscv_vadd_vv_i32m1_mu(m_even, vcontrib, vcontrib, veven_delta, vl);

        vbool32_t m_keep = __riscv_vmsge_vx_i32m1_b32(vv, min_value, vl);
        m_keep = __riscv_vmand_mm_b32(m_keep, m_valid, vl);

        vkept = __riscv_vadd_vx_u32m1_mu(m_keep, vkept, vkept, 1u, vl);

        vint32m1_t vkeep_delta = __riscv_vsub_vv_i32m1(vv, vcontrib, vl);
        vcontrib = __riscv_vadd_vv_i32m1_mu(m_keep, vcontrib, vcontrib, vkeep_delta, vl);

        vbool32_t mb;

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 0u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc0 = __riscv_vadd_vv_i32m1_mu(mb, vacc0, vacc0, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 1u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc1 = __riscv_vadd_vv_i32m1_mu(mb, vacc1, vacc1, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 2u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc2 = __riscv_vadd_vv_i32m1_mu(mb, vacc2, vacc2, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 3u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc3 = __riscv_vadd_vv_i32m1_mu(mb, vacc3, vacc3, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 4u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc4 = __riscv_vadd_vv_i32m1_mu(mb, vacc4, vacc4, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 5u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc5 = __riscv_vadd_vv_i32m1_mu(mb, vacc5, vacc5, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 6u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc6 = __riscv_vadd_vv_i32m1_mu(mb, vacc6, vacc6, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 7u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc7 = __riscv_vadd_vv_i32m1_mu(mb, vacc7, vacc7, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 8u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc8 = __riscv_vadd_vv_i32m1_mu(mb, vacc8, vacc8, vcontrib, vl);

        mb = __riscv_vmseq_vx_u32m1_b32(vbucket, 9u, vl);
        mb = __riscv_vmand_mm_b32(mb, m_valid, vl);
        vacc9 = __riscv_vadd_vv_i32m1_mu(mb, vacc9, vacc9, vcontrib, vl);
    }

    vuint32m1_t vkept_sum = __riscv_vredsum_vs_u32m1_u32m1(vkept, vzero_u, vl);
    uint32_t kept_out[1];
    __riscv_vse32_v_u32m1(kept_out, vkept_sum, 1);
    kept = (int)kept_out[0];

    vint32m1_t vsum0 = __riscv_vredsum_vs_i32m1_i32m1(vacc0, vzero_i, vl);
    vint32m1_t vsum1 = __riscv_vredsum_vs_i32m1_i32m1(vacc1, vzero_i, vl);
    vint32m1_t vsum2 = __riscv_vredsum_vs_i32m1_i32m1(vacc2, vzero_i, vl);
    vint32m1_t vsum3 = __riscv_vredsum_vs_i32m1_i32m1(vacc3, vzero_i, vl);
    vint32m1_t vsum4 = __riscv_vredsum_vs_i32m1_i32m1(vacc4, vzero_i, vl);
    vint32m1_t vsum5 = __riscv_vredsum_vs_i32m1_i32m1(vacc5, vzero_i, vl);
    vint32m1_t vsum6 = __riscv_vredsum_vs_i32m1_i32m1(vacc6, vzero_i, vl);
    vint32m1_t vsum7 = __riscv_vredsum_vs_i32m1_i32m1(vacc7, vzero_i, vl);
    vint32m1_t vsum8 = __riscv_vredsum_vs_i32m1_i32m1(vacc8, vzero_i, vl);
    vint32m1_t vsum9 = __riscv_vredsum_vs_i32m1_i32m1(vacc9, vzero_i, vl);

    int32_t tmp[1];
    int maxb = bucket_count;
    if (maxb > 10) {
        maxb = 10;
    }

    if (maxb > 0) {
        __riscv_vse32_v_i32m1(tmp, vsum0, 1);
        bucket_sum[0] = tmp[0];
    }
    if (maxb > 1) {
        __riscv_vse32_v_i32m1(tmp, vsum1, 1);
        bucket_sum[1] = tmp[0];
    }
    if (maxb > 2) {
        __riscv_vse32_v_i32m1(tmp, vsum2, 1);
        bucket_sum[2] = tmp[0];
    }
    if (maxb > 3) {
        __riscv_vse32_v_i32m1(tmp, vsum3, 1);
        bucket_sum[3] = tmp[0];
    }
    if (maxb > 4) {
        __riscv_vse32_v_i32m1(tmp, vsum4, 1);
        bucket_sum[4] = tmp[0];
    }
    if (maxb > 5) {
        __riscv_vse32_v_i32m1(tmp, vsum5, 1);
        bucket_sum[5] = tmp[0];
    }
    if (maxb > 6) {
        __riscv_vse32_v_i32m1(tmp, vsum6, 1);
        bucket_sum[6] = tmp[0];
    }
    if (maxb > 7) {
        __riscv_vse32_v_i32m1(tmp, vsum7, 1);
        bucket_sum[7] = tmp[0];
    }
    if (maxb > 8) {
        __riscv_vse32_v_i32m1(tmp, vsum8, 1);
        bucket_sum[8] = tmp[0];
    }
    if (maxb > 9) {
        __riscv_vse32_v_i32m1(tmp, vsum9, 1);
        bucket_sum[9] = tmp[0];
    }

    return kept;
}
