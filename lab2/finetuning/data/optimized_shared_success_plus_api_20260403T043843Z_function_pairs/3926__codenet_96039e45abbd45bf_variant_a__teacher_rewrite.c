/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3926
 * Dataset record id: teacher::codenet_96039e45abbd45bf_variant_a::grounded_direct_v1
 * sample_id: codenet_96039e45abbd45bf_variant_a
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
int sieve_stride_reduce(int maxn, unsigned char *prime, const int *data, int step, long long *reduction) {
    if (maxn < 1 || prime == 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    for (int i = 0; i <= maxn; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int p = 2; p <= maxn / p; ++p) {
        if (prime[p] == 0) {
            continue;
        }
        for (int composite = p * p; composite <= maxn; composite += p) {
            prime[composite] = 0;
        }
    }

    if (step <= 0) {
        step = 1;
    }

    long long sum = 0;
    int kept = 0;
    for (int i = 2; i <= maxn; i += step) {
        const int *cell = data ? (data + i) : 0;
        if (prime[i]) {
            int v = cell ? *cell : i;
            if ((v & 1) == 0) {
                sum += (long long)v * (i + 1);
                ++kept;
            } else {
                sum += (long long)v;
            }
        } else if (cell && *cell < 0) {
            sum -= (long long)(*cell);
        }
    }

    if (reduction) {
        *reduction = sum;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_reduce(int maxn, unsigned char *prime, const int *data, int step, long long *reduction)
{
    if (maxn < 1 || prime == 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    for (int i = 0; i <= maxn; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int p = 2; p <= maxn / p; ++p) {
        if (prime[p] == 0) {
            continue;
        }
        for (int composite = p * p; composite <= maxn; composite += p) {
            prime[composite] = 0;
        }
    }

    if (step <= 0) {
        step = 1;
    }

    long long sum = 0;
    int kept = 0;
    if (maxn >= 2) {
        const ptrdiff_t prime_stride = (ptrdiff_t)step;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
        const vuint32m1_t v_off = __riscv_vmul_vx_u32m1(vidx, (uint32_t)step, vlmax);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);

        const uint8_t *p_ptr = (const uint8_t *)(prime + 2);
        int base_i = 2;

        if (data) {
            const ptrdiff_t data_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
            const int32_t *d_ptr = (const int32_t *)(data + 2);

            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint32m1_t vkept = vzero32;

            while (base_i <= maxn) {
                size_t remaining = (size_t)(((maxn - base_i) / step) + 1);
                size_t chunk = remaining < vlmax ? remaining : vlmax;

                vbool32_t mask_active =
                    __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

                vuint8mf4_t vprime = __riscv_vlse8_v_u8mf4_m(mask_active, p_ptr, prime_stride, vlmax);
                vbool32_t mask_prime = __riscv_vmsne_vx_u8mf4_b32(vprime, (uint8_t)0, vlmax);
                mask_prime = __riscv_vmand_mm_b32(mask_prime, mask_active, vlmax);

                const vint32m1_t vv = __riscv_vlse32_v_i32m1_m(mask_active, d_ptr, data_stride, vlmax);
                const vint32m1_t v_and1 = __riscv_vand_vx_i32m1(vv, 1, vlmax);
                const vbool32_t mask_even = __riscv_vmseq_vx_i32m1_b32(v_and1, 0, vlmax);

                const vbool32_t mask_prime_even = __riscv_vmand_mm_b32(mask_prime, mask_even, vlmax);
                const vbool32_t mask_prime_odd =
                    __riscv_vmand_mm_b32(mask_prime, __riscv_vmnot_m_b32(mask_even, vlmax), vlmax);

                const vuint32m1_t v_ip1 =
                    __riscv_vadd_vx_u32m1(v_off, (uint32_t)(base_i + 1), vlmax);
                const vint64m2_t vprod = __riscv_vwmulsu_vv_i64m2(vv, v_ip1, vlmax);
                vsum = __riscv_vadd_vv_i64m2_m(mask_prime_even, vsum, vprod, vlmax);

                const vint64m2_t vv64 = __riscv_vsext_vf2_i64m2(vv, vlmax);
                vsum = __riscv_vadd_vv_i64m2_m(mask_prime_odd, vsum, vv64, vlmax);

                const vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vlmax);
                vbool32_t mask_nonprime_neg =
                    __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(mask_prime, vlmax), mask_neg, vlmax);
                mask_nonprime_neg = __riscv_vmand_mm_b32(mask_nonprime_neg, mask_active, vlmax);

                const vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vlmax);
                const vint64m2_t vneg64 = __riscv_vsext_vf2_i64m2(vneg, vlmax);
                vsum = __riscv_vadd_vv_i64m2_m(mask_nonprime_neg, vsum, vneg64, vlmax);

                vkept = __riscv_vadd_vv_i32m1_m(mask_prime_even, vkept, vone32, vlmax);

                const size_t advance = chunk * (size_t)step;
                base_i += (int)advance;
                p_ptr += advance;
                d_ptr += advance;
            }

            const vint64m1_t vzero64m1 = __riscv_vmv_v_x_i64m1(0, vlmax);
            const vint64m1_t v_sum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64m1, vlmax);
            sum = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum_red);

            const vint32m1_t v_kept_red = __riscv_vredsum_vs_i32m1_i32m1(vkept, vzero32, vlmax);
            kept = __riscv_vmv_x_s_i32m1_i32(v_kept_red);
        } else {
            vuint64m2_t vsum = __riscv_vmv_v_x_u64m2(0, vlmax);
            vint32m1_t vkept = vzero32;

            while (base_i <= maxn) {
                size_t remaining = (size_t)(((maxn - base_i) / step) + 1);
                size_t chunk = remaining < vlmax ? remaining : vlmax;

                vbool32_t mask_active =
                    __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

                vuint8mf4_t vprime = __riscv_vlse8_v_u8mf4_m(mask_active, p_ptr, prime_stride, vlmax);
                vbool32_t mask_prime = __riscv_vmsne_vx_u8mf4_b32(vprime, (uint8_t)0, vlmax);
                mask_prime = __riscv_vmand_mm_b32(mask_prime, mask_active, vlmax);

                const vuint32m1_t v_i = __riscv_vadd_vx_u32m1(v_off, (uint32_t)base_i, vlmax);
                const vuint32m1_t v_ip1 =
                    __riscv_vadd_vx_u32m1(v_off, (uint32_t)(base_i + 1), vlmax);

                const vuint32m1_t v_and1 = __riscv_vand_vx_u32m1(v_i, 1u, vlmax);
                const vbool32_t mask_even = __riscv_vmseq_vx_u32m1_b32(v_and1, 0u, vlmax);
                const vbool32_t mask_prime_even = __riscv_vmand_mm_b32(mask_prime, mask_even, vlmax);
                const vbool32_t mask_prime_odd =
                    __riscv_vmand_mm_b32(mask_prime, __riscv_vmnot_m_b32(mask_even, vlmax), vlmax);

                const vuint64m2_t vprod = __riscv_vwmulu_vv_u64m2(v_i, v_ip1, vlmax);
                vsum = __riscv_vadd_vv_u64m2_m(mask_prime_even, vsum, vprod, vlmax);

                const vuint64m2_t vi64 = __riscv_vwcvtu_x_x_v_u64m2(v_i, vlmax);
                vsum = __riscv_vadd_vv_u64m2_m(mask_prime_odd, vsum, vi64, vlmax);

                vkept = __riscv_vadd_vv_i32m1_m(mask_prime_even, vkept, vone32, vlmax);

                const size_t advance = chunk * (size_t)step;
                base_i += (int)advance;
                p_ptr += advance;
            }

            const vuint64m1_t vzero64m1 = __riscv_vmv_v_x_u64m1(0, vlmax);
            const vuint64m1_t v_sum_red = __riscv_vredsum_vs_u64m2_u64m1(vsum, vzero64m1, vlmax);
            sum = (long long)__riscv_vmv_x_s_u64m1_u64(v_sum_red);

            const vint32m1_t v_kept_red = __riscv_vredsum_vs_i32m1_i32m1(vkept, vzero32, vlmax);
            kept = __riscv_vmv_x_s_i32m1_i32(v_kept_red);
        }
    }

    if (reduction) {
        *reduction = sum;
    }
    return kept;
}
