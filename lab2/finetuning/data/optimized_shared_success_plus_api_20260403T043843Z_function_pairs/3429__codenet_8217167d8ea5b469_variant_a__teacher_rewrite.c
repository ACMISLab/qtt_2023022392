/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3429
 * Dataset record id: teacher::codenet_8217167d8ea5b469_variant_a::grounded_direct_v1
 * sample_id: codenet_8217167d8ea5b469_variant_a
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
int sieve_stride_score(int n, unsigned char *is_prime, int stride, long long *score) {
    if (is_prime == 0 || score == 0 || n < 0) {
        return -1;
    }

    for (int i = 0; i <= n; ++i) {
        *(is_prime + i) = 1u;
    }
    if (n >= 0) {
        is_prime[0] = 0u;
    }
    if (n >= 1) {
        is_prime[1] = 0u;
    }

    for (int p = 2; (long long)p * (long long)p <= n; ++p) {
        if (*(is_prime + p) == 0u) {
            continue;
        }
        int start = p * p;
        for (int j = start; j <= n; j += p) {
            *(is_prime + j) = 0u;
        }
    }

    if (stride < 1) {
        stride = 1;
    }

    long long acc = 0;
    int hits = 0;
    for (int i = 2; i <= n; i += stride) {
        if (*(is_prime + i) != 0u) {
            acc += (long long)i * (hits + 1);
            ++hits;
        } else if ((i & 1) == 0) {
            acc -= (long long)(i >> 1);
        }
    }

    *score = acc;
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_score(int n, unsigned char *is_prime, int stride, long long *score)
{
    if (is_prime == 0 || score == 0 || n < 0) {
        return -1;
    }

    uint8_t *prime = (uint8_t *)is_prime;
    int len = n + 1;
    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1(prime + i, vone, vl);
        i += (int)vl;
    }
    if (n >= 0) {
        prime[0] = 0u;
    }
    if (n >= 1) {
        prime[1] = 0u;
    }

    for (int p = 2; (long long)p * (long long)p <= n; ++p) {
        if (prime[p] == 0u) {
            continue;
        }
        int start = p * p;
        int j = start;
        ptrdiff_t stride_b = (ptrdiff_t)p;
        while (j <= n) {
            size_t remaining = (size_t)((n - j) / p + 1);
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1(prime + j, stride_b, vzero, vl);
            j += (int)(vl * (size_t)p);
        }
    }

    if (stride < 1) {
        stride = 1;
    }

    int hits = 0;
    long long acc = 0;

    if (n >= 2) {
        int count = (n - 2) / stride + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t v_off = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vlmax);

        vuint64m2_t vacc_prime = __riscv_vmv_v_x_u64m2(0u, vlmax);
        vuint64m2_t vacc_pen = __riscv_vmv_v_x_u64m2(0u, vlmax);

        int base_i = 2;
        int remaining = count;
        ptrdiff_t byte_stride = (ptrdiff_t)stride;

        while (remaining > 0) {
            size_t chunk = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;

            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
            const uint8_t *p_ptr = prime + base_i;
            vuint8mf4_t vprime = __riscv_vlse8_v_u8mf4_m(m_active, p_ptr, byte_stride, vlmax);

            vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, (uint8_t)0, vlmax);
            mprime = __riscv_vmand_mm_b32(mprime, m_active, vlmax);

            const vuint32m1_t v_i = __riscv_vadd_vx_u32m1(v_off, (uint32_t)base_i, vlmax);

            vuint32m1_t vio = __riscv_viota_m_u32m1(mprime, vlmax);
            vuint32m1_t vcoeff = __riscv_vadd_vx_u32m1(vio, (uint32_t)hits + 1u, vlmax);

            const vuint64m2_t vprod = __riscv_vwmulu_vv_u64m2(v_i, vcoeff, vlmax);
            vacc_prime = __riscv_vadd_vv_u64m2_m(mprime, vacc_prime, vprod, vlmax);

            const vuint32m1_t v_and1 = __riscv_vand_vx_u32m1(v_i, 1u, vlmax);
            const vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(v_and1, 0u, vlmax);
            vbool32_t m_pen = __riscv_vmandn_mm_b32(m_even, mprime, vlmax);
            m_pen = __riscv_vmand_mm_b32(m_pen, m_active, vlmax);

            const vuint32m1_t v_half = __riscv_vsrl_vx_u32m1(v_i, 1, vlmax);
            const vuint64m2_t v_half64 = __riscv_vwaddu_vx_u64m2(v_half, 0u, vlmax);
            vacc_pen = __riscv_vadd_vv_u64m2_m(m_pen, vacc_pen, v_half64, vlmax);

            hits += (int)__riscv_vcpop_m_b32(mprime, vlmax);

            base_i += (int)(chunk * (size_t)stride);
            remaining -= (int)chunk;
        }

        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0u, (size_t)1);
        vuint64m1_t sum_p = __riscv_vredsum_vs_u64m2_u64m1(vacc_prime, vzero, vlmax);
        vuint64m1_t sum_n = __riscv_vredsum_vs_u64m2_u64m1(vacc_pen, vzero, vlmax);

        uint64_t acc_p = __riscv_vmv_x_s_u64m1_u64(sum_p);
        uint64_t acc_n = __riscv_vmv_x_s_u64m1_u64(sum_n);
        acc = (long long)acc_p - (long long)acc_n;
    }

    *score = acc;
    return hits;
}
