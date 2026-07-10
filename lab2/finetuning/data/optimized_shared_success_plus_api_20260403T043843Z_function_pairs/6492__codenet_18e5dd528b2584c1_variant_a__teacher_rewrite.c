/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6492
 * Dataset record id: teacher::codenet_18e5dd528b2584c1_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18e5dd528b2584c1_variant_a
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
int sum_nonprime_stride(const int *input, int n, int stride, int *nonprime_mask) {
    int total = 0;

    if (input == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int x = *(input + i);
        int is_prime = 1;

        if (x < 2) {
            is_prime = 0;
        } else {
            for (int d = 2; d * d <= x; ++d) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (nonprime_mask != 0) {
            *(nonprime_mask + i) = is_prime ? 0 : 1;
        }

        if (!is_prime) {
            total += x;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_nonprime_stride(const int *input, int n, int stride, int *nonprime_mask)
{
    if (input == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = 1 + (n - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int32_t *base_ptr = (const int32_t *)(input + (ptrdiff_t)k * (ptrdiff_t)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);

        vbool32_t m_candidate = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vbool32_t m_prime = m_candidate;

        for (int d = 2; d <= 46340; ++d) {
            int dd = d * d;
            vbool32_t m_ge_dd = __riscv_vmsgt_vx_i32m1_b32(vx, dd - 1, vl);
            vbool32_t m_need = __riscv_vmand_mm_b32(m_prime, m_ge_dd, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_div_need = __riscv_vmand_mm_b32(m_need, m_div, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_div_need, vl), vl);
        }

        vbool32_t m_nonprime = __riscv_vmnot_m_b32(m_prime, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_nonprime, vacc, vx, vl);

        if (nonprime_mask != 0) {
            vint32m1_t vmask = __riscv_vmv_v_x_i32m1(0, vl);
            vmask = __riscv_vadd_vx_i32m1_m(m_nonprime, vmask, 1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(nonprime_mask + (ptrdiff_t)k * (ptrdiff_t)stride), byte_stride, vmask, vl);
        }

        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
