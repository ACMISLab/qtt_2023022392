/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4140
 * Dataset record id: teacher::codenet_9ef15347ccd9361a_variant_a::grounded_direct_v1
 * sample_id: codenet_9ef15347ccd9361a_variant_a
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
int prime_stride_conditional_reduce(int n, const int *data, int stride, unsigned char *composite, long long *reduced_sum)
{
    int i, j, k;
    int prime_count;
    long long sum;

    if (n < 2 || data == 0 || composite == 0 || reduced_sum == 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i <= n; ++i) {
        composite[i] = 0;
    }
    for (i = 4; i <= n; i += 2) {
        composite[i] = 1;
    }

    for (i = 3; i <= n / i; i += 2) {
        if (composite[i]) {
            continue;
        }
        for (j = i * i; j <= n; j += (i << 1)) {
            composite[j] = 1;
        }
    }

    sum = 0;
    prime_count = 0;

    {
        long long v2 = data[0];
        if (v2 < 0) {
            v2 = -v2;
        }
        sum += v2 * 2LL;
        prime_count = 1;
    }

    for (i = 3, k = 1; i <= n; i += 2, ++k) {
        long long v;
        if (composite[i]) {
            continue;
        }
        v = data[k * stride];
        if ((i & 3) == 1) {
            if (v > i) {
                v -= i;
            }
        } else {
            if (v < i) {
                v += i;
            }
        }
        sum += v;
        ++prime_count;
    }

    *reduced_sum = sum;
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_conditional_reduce(int n, const int *data, int stride, unsigned char *composite, long long *reduced_sum)
{
    int i, j;

    if (n < 2 || data == 0 || composite == 0 || reduced_sum == 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i <= n; ++i) {
        composite[i] = 0;
    }
    for (i = 4; i <= n; i += 2) {
        composite[i] = 1;
    }

    for (i = 3; i <= n / i; i += 2) {
        if (composite[i]) {
            continue;
        }
        for (j = i * i; j <= n; j += (i << 1)) {
            composite[j] = 1;
        }
    }

    long long sum = 0;
    long long v2 = (long long)data[0];
    if (v2 < 0) {
        v2 = -v2;
    }
    sum += v2 * 2LL;

    int prime_count = 1;

    if (n >= 3) {
        const int odd_total = ((n - 3) / 2) + 1;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
        const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);

        vint64m8_t vsum = __riscv_vmv_v_x_i64m8(0, vlmax);
        vint32m4_t vpcnt = __riscv_vmv_v_x_i32m4(0, vlmax);

        for (int t = 0; t < odd_total; t += (int)vlmax) {
            int remaining = odd_total - t;
            uint32_t rem = (remaining < (int)vlmax) ? (uint32_t)remaining : (uint32_t)vlmax;
            vbool8_t m_valid = __riscv_vmsltu_vx_u32m4_b8(vid, rem, vlmax);

            const int p0 = 3 + (t << 1);
            const uint8_t *comp_base = (const uint8_t *)(composite + p0);
            vuint8m1_t vcomp = __riscv_vlse8_v_u8m1_m(m_valid, comp_base, (ptrdiff_t)2, vlmax);
            vbool8_t m_prime = __riscv_vmand_mm_b8(__riscv_vmseq_vx_u8m1_b8(vcomp, 0, vlmax), m_valid, vlmax);

            const int k0 = 1 + t;
            const int32_t *data_base = (const int32_t *)(data + (ptrdiff_t)k0 * stride);
            vint32m4_t vraw = __riscv_vlse32_v_i32m4_m(m_prime, data_base, byte_stride, vlmax);

            vuint32m4_t vstep2 = __riscv_vsll_vx_u32m4(vid, 1, vlmax);
            vuint32m4_t vp_u = __riscv_vadd_vx_u32m4(vstep2, (uint32_t)p0, vlmax);
            vuint32m4_t vmod = __riscv_vand_vx_u32m4(vp_u, 3u, vlmax);
            vbool8_t m_mod1 = __riscv_vmseq_vx_u32m4_b8(vmod, 1u, vlmax);
            vbool8_t m_mod3 = __riscv_vmsne_vx_u32m4_b8(vmod, 1u, vlmax);

            const vint32m4_t vp32 = __riscv_vreinterpret_v_u32m4_i32m4(vp_u);
            const vint64m8_t vp64 = __riscv_vwadd_vx_i64m8(vp32, 0, vlmax);
            vint64m8_t vval = __riscv_vwadd_vx_i64m8(vraw, 0, vlmax);

            vbool8_t m_gt = __riscv_vmsgt_vv_i64m8_b8(vval, vp64, vlmax);
            vbool8_t m_lt = __riscv_vmslt_vv_i64m8_b8(vval, vp64, vlmax);

            vbool8_t m_sub = __riscv_vmand_mm_b8(m_prime, __riscv_vmand_mm_b8(m_mod1, m_gt, vlmax), vlmax);
            vbool8_t m_add = __riscv_vmand_mm_b8(m_prime, __riscv_vmand_mm_b8(m_mod3, m_lt, vlmax), vlmax);

            vval = __riscv_vsub_vv_i64m8_m(m_sub, vval, vp64, vlmax);
            vval = __riscv_vadd_vv_i64m8_m(m_add, vval, vp64, vlmax);

            vsum = __riscv_vadd_vv_i64m8_m(m_prime, vsum, vval, vlmax);
            vpcnt = __riscv_vadd_vx_i32m4_m(m_prime, vpcnt, 1, vlmax);
        }

        __riscv_vsetvl_e64m8(vlmax);
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        const long long vec_sum = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m8_i64m1(vsum, vzero64, vlmax));

        __riscv_vsetvl_e32m4(vlmax);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        const int odd_primes = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(vpcnt, vzero32, vlmax));

        sum += vec_sum;
        prime_count += odd_primes;
    }

    *reduced_sum = sum;
    return prime_count;
}
