/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2033
 * Dataset record id: teacher::codenet_49588e3a401b7608_variant_a::grounded_direct_v1
 * sample_id: codenet_49588e3a401b7608_variant_a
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
long long mark_probable_primes_strided(const int *values, int count, int stride, const unsigned short *divisors, int divisor_count, unsigned char *flags) {
    if (!values || !divisors || !flags || count <= 0 || stride <= 0 || divisor_count <= 0) {
        return 0;
    }

    long long accepted_sum = 0;

    for (int i = 0; i < count; ++i) {
        int n = values[i * stride];
        int composite = (n < 2);

        if (!composite) {
            for (int j = 0; j < divisor_count; ++j) {
                unsigned int d = divisors[j];
                if (d < 2u) {
                    continue;
                }
                if (d * d > (unsigned int)n) {
                    break;
                }
                if (n % (int)d == 0) {
                    composite = 1;
                    break;
                }
            }
        }

        if (composite) {
            flags[i] = 0;
        } else {
            flags[i] = 1;
            accepted_sum += n;
        }
    }

    return accepted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long mark_probable_primes_strided(const int *values, int count, int stride, const unsigned short *divisors, int divisor_count, unsigned char *flags)
{
    if (!values || !divisors || !flags || count <= 0 || stride <= 0 || divisor_count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
    vint64m8_t vacc64 = __riscv_vmv_v_x_i64m8(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(count - i));

        const int *base = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m4_t vn = __riscv_vlse32_v_i32m4(base, byte_stride, vl);

        vbool8_t m_prime = __riscv_vmsge_vx_i32m4_b8(vn, 2, vl);
        vuint32m4_t vn_u = __riscv_vreinterpret_v_i32m4_u32m4(vn);

        for (int j = 0; j < divisor_count; ++j) {
            unsigned int d = divisors[j];
            if (d < 2u) {
                continue;
            }

            unsigned int dd = d * d;
            vbool8_t m_ge = __riscv_vmsgeu_vx_u32m4_b8(vn_u, dd, vl);
            vbool8_t m_need = __riscv_vmand_mm_b8(m_prime, m_ge, vl);

            vuint32m4_t vrem = __riscv_vremu_vx_u32m4(vn_u, d, vl);
            vbool8_t m_div0 = __riscv_vmseq_vx_u32m4_b8(vrem, 0u, vl);
            vbool8_t m_comp = __riscv_vmand_mm_b8(m_need, m_div0, vl);

            vbool8_t m_notcomp = __riscv_vmnot_m_b8(m_comp, vl);
            m_prime = __riscv_vmand_mm_b8(m_prime, m_notcomp, vl);
        }

        vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t vflag = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_prime, vl);
        __riscv_vse8_v_u8m1(flags + i, vflag, vl);

        vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vsel32 = __riscv_vmerge_vvm_i32m4(vzero32, vn, m_prime, vl);
        vint64m8_t vsel64 = __riscv_vsext_vf2_i64m8(vsel32, vl);
        vacc64 = __riscv_vadd_vv_i64m8(vacc64, vsel64, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m8_i64m1(vacc64, vzero, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vsum, 1);
    return (long long)tmp[0];
}
