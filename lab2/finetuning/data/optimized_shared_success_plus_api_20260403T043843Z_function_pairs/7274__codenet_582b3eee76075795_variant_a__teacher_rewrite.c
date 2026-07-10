/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7274
 * Dataset record id: teacher::codenet_582b3eee76075795_variant_a::grounded_direct_v1
 * sample_id: codenet_582b3eee76075795_variant_a
 * split: test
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
int reduce_prime_weighted_stride(const int *data, int n, int stride, int bias) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        int x = data[i * stride] + bias;
        if (x < 0) {
            x = -x;
        }

        if (x < 2) {
            continue;
        }

        int is_prime = 1;
        if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            for (int d = 3; d * d <= x; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            acc += x;
        } else {
            acc -= (x & 7);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_prime_weighted_stride(const int *data, int n, int stride, int bias)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int32_t *base = (const int32_t *)data;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vint32m1_t vsrc =
            __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
        vint32m1_t vx = __riscv_vadd_vx_i32m1(vsrc, (int32_t)bias, vlmax);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vlmax);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vx, vneg, vlmax);

        vbool32_t m_lt2 = __riscv_vmslt_vx_i32m1_b32(vabs, 2, vlmax);
        vbool32_t m_ge2 = __riscv_vmnot_m_b32(m_lt2, vlmax);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vabs, 2, vlmax);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vabs, 1, vlmax);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vlmax);
        vbool32_t m_not_even = __riscv_vmnot_m_b32(m_even, vlmax);
        vbool32_t m_not_eq2 = __riscv_vmnot_m_b32(m_eq2, vlmax);
        vbool32_t m_gt2 = __riscv_vmand_mm_b32(m_ge2, m_not_eq2, vlmax);

        vbool32_t m_prime_odds = __riscv_vmand_mm_b32(m_gt2, m_not_even, vlmax);
        vbool32_t m_active = m_prime_odds;

        for (int d = 3;; d += 2) {
            long long dd = (long long)d * (long long)d;
            if (dd > 2147483647LL) {
                break;
            }
            vbool32_t m_lt_dd = __riscv_vmslt_vx_i32m1_b32(vabs, (int32_t)dd, vlmax);
            vbool32_t m_ge_dd = __riscv_vmnot_m_b32(m_lt_dd, vlmax);
            vbool32_t m_need = __riscv_vmand_mm_b32(m_active, m_ge_dd, vlmax);
            if (__riscv_vcpop_m_b32(m_need, vlmax) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, d, vlmax);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vlmax);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div, vlmax);
            vbool32_t m_not_comp = __riscv_vmnot_m_b32(m_comp, vlmax);
            m_active = __riscv_vmand_mm_b32(m_active, m_not_comp, vlmax);
        }

        vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_active, vlmax);
        vbool32_t m_not_prime = __riscv_vmnot_m_b32(m_prime, vlmax);
        vbool32_t m_comp = __riscv_vmand_mm_b32(m_ge2, m_not_prime, vlmax);

        vint32m1_t vand7 = __riscv_vand_vx_i32m1(vabs, 7, vlmax);
        vint32m1_t vcomp = __riscv_vneg_v_i32m1(vand7, vlmax);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vcomp, m_comp, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vabs, m_prime, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int acc = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < n; ++i) {
        int x = base[(ptrdiff_t)i * (ptrdiff_t)stride] + bias;
        if (x < 0) x = -x;
        if (x < 2) continue;
        int is_prime = 1;
        if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            for (int d = 3; d * d <= x; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }
        if (is_prime) {
            acc += x;
        } else {
            acc -= (x & 7);
        }
    }

    return acc;
}
