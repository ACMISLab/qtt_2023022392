/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3977
 * Dataset record id: teacher::codenet_987653cf666bea1c_variant_a::grounded_direct_v1
 * sample_id: codenet_987653cf666bea1c_variant_a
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
int classify_stride_primes(const int *values, int count, int stride, int *labels) {
    int sum = 0;
    if (!values || !labels || count <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < count; ++i) {
        int n = values[i * stride];
        int is_composite = 0;

        if (n <= 1) {
            labels[i] = 0;
            continue;
        }

        if ((n & 1) == 0) {
            is_composite = (n != 2);
        } else {
            for (int d = 3; d <= n / d; d += 2) {
                if (n % d == 0) {
                    is_composite = 1;
                    break;
                }
            }
        }

        if (is_composite) {
            labels[i] = -1;
            sum -= n;
        } else {
            labels[i] = 1;
            sum += n;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int classify_stride_primes(const int *values, int count, int stride, int *labels)
{
    if (!values || !labels || count <= 0 || stride <= 0) {
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_valid = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);

        vbool32_t m_valid_even = __riscv_vmand_mm_b32(m_valid, m_even, vl);
        vbool32_t m_composite_even =
            __riscv_vmand_mm_b32(m_valid_even, __riscv_vmnot_m_b32(m_is2, vl), vl);
        vbool32_t m_odd = __riscv_vmand_mm_b32(m_valid, __riscv_vmnot_m_b32(m_even, vl), vl);

        vbool32_t m_composite_odd =
            __riscv_vmseq_vx_i32m1_b32(__riscv_vmv_v_x_i32m1(0, vl), 1, vl);

        for (int d = 3;; d += 2) {
            int d2 = d * d;
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, d2, vl);
            vbool32_t m_active =
                __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
            vbool32_t m_check = __riscv_vmand_mm_b32(m_active, m_ge, vl);
            if (__riscv_vcpop_m_b32(m_check, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_div0, m_check, vl);
            m_composite_odd = __riscv_vmor_mm_b32(m_composite_odd, m_hit, vl);
        }

        vbool32_t m_prime_odd =
            __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
        vbool32_t m_prime = __riscv_vmor_mm_b32(m_is2, m_prime_odd, vl);
        vbool32_t m_composite = __riscv_vmor_mm_b32(m_composite_even, m_composite_odd, vl);

        vint32m1_t vlabels = __riscv_vmv_v_x_i32m1(0, vl);
        vlabels = __riscv_vmerge_vxm_i32m1(vlabels, 1, m_prime, vl);
        vlabels = __riscv_vmerge_vxm_i32m1(vlabels, -1, m_composite, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vmul_vv_i32m1(v, vlabels, vl), vl);
        __riscv_vse32_v_i32m1(labels + i, vlabels, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum;
    __riscv_vse32_v_i32m1(&sum, vred, 1);
    return sum;
}
