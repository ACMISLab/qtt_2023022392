/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6487
 * Dataset record id: teacher::codenet_18557d70d7f9fd7b_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18557d70d7f9fd7b_variant_a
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
int strided_modpow_conditional_sum(const int *x, const unsigned int *e, const int *flag, int n, int stride, int mod) {
    if (x == 0 || e == 0 || flag == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 0;
    int i = 0;
    while (i < n) {
        int idx = i * stride;
        long long base = x[idx] % mod;
        if (base < 0) {
            base += mod;
        }

        unsigned int p = e[i];
        long long term = 1 % mod;
        while (p > 0U) {
            if (p & 1U) {
                term = (term * base) % mod;
            }
            base = (base * base) % mod;
            p >>= 1U;
        }

        if (flag[i] > 0) {
            acc += term;
        } else if (flag[i] < 0) {
            acc -= term;
        }

        if (acc >= mod || acc <= -mod) {
            acc %= mod;
        }
        i++;
    }

    acc %= mod;
    if (acc < 0) {
        acc += mod;
    }
    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_modpow_conditional_sum(const int *x, const unsigned int *e, const int *flag, int n, int stride, int mod)
{
    if (x == 0 || e == 0 || flag == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const long long llmod = (long long)mod;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t n_u = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e64m1(n_u);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (size_t i = 0; i < n_u; ) {
        size_t vl = __riscv_vsetvl_e32mf2(n_u - i);

        const int32_t *x_ptr = (const int32_t *)(x + i * (size_t)stride);
        vint32mf2_t vx32 = __riscv_vlse32_v_i32mf2(x_ptr, byte_stride, vl);
        vint32mf2_t vflag32 = __riscv_vle32_v_i32mf2((const int32_t *)(flag + i), vl);
        vuint32mf2_t vp32 = __riscv_vle32_v_u32mf2((const uint32_t *)(e + i), vl);

        vint64m1_t vbase = __riscv_vsext_vf2_i64m1(vx32, vl);
        vuint64m1_t vp = __riscv_vzext_vf2_u64m1(vp32, vl);

        vbase = __riscv_vrem_vx_i64m1(vbase, llmod, vl);
        vbool64_t m_neg = __riscv_vmslt_vx_i64m1_b64(vbase, 0, vl);
        vbase = __riscv_vadd_vx_i64m1_m(m_neg, vbase, llmod, vl);

        vint64m1_t vterm = __riscv_vmv_v_x_i64m1(1, vl);

        for (;;) {
            vbool64_t m_any = __riscv_vmsne_vx_u64m1_b64(vp, 0, vl);
            if (__riscv_vcpop_m_b64(m_any, vl) == 0) {
                break;
            }

            vuint64m1_t vlsb = __riscv_vand_vx_u64m1(vp, 1, vl);
            vbool64_t m_odd = __riscv_vmsne_vx_u64m1_b64(vlsb, 0, vl);
            vterm = __riscv_vmul_vv_i64m1_m(m_odd, vterm, vbase, vl);
            vterm = __riscv_vrem_vx_i64m1(vterm, llmod, vl);

            vint64m1_t vsq = __riscv_vmul_vv_i64m1(vbase, vbase, vl);
            vbase = __riscv_vrem_vx_i64m1(vsq, llmod, vl);
            vp = __riscv_vsrl_vx_u64m1(vp, 1, vl);
        }

        vbool64_t m_pos = __riscv_vmsgt_vx_i32mf2_b64(vflag32, 0, vl);
        vbool64_t m_negf = __riscv_vmslt_vx_i32mf2_b64(vflag32, 0, vl);

        vacc = __riscv_vadd_vv_i64m1_m(m_pos, vacc, vterm, vl);
        vacc = __riscv_vsub_vv_i64m1_m(m_negf, vacc, vterm, vl);

        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    long long acc = __riscv_vmv_x_s_i64m1_i64(vred);

    acc %= llmod;
    if (acc < 0) {
        acc += llmod;
    }
    return (int)acc;
}
