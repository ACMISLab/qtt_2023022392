/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6501
 * Dataset record id: teacher::codenet_19bb93d847a8c80f_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19bb93d847a8c80f_variant_a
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
int select_primes_strided(const int *input, int length, int stride, int *selected, long long *selected_sum) {
    if (input == 0 || selected == 0 || length <= 0) {
        if (selected_sum != 0) {
            *selected_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int out_count = 0;
    long long sum = 0;

    for (int i = 0; i < length; i += stride) {
        int x = *(input + i);
        if (x < 2) {
            continue;
        }

        int is_prime = 1;
        for (int d = 2; (long long)d * (long long)d <= (long long)x; ++d) {
            if (x % d == 0) {
                is_prime = 0;
                break;
            }
        }

        if (is_prime) {
            *(selected + out_count) = x;
            sum += x;
            out_count++;
        }
    }

    if (selected_sum != 0) {
        *selected_sum = sum;
    }

    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_primes_strided(const int *input, int length, int stride, int *selected, long long *selected_sum)
{
    if (input == 0 || selected == 0 || length <= 0) {
        if (selected_sum != 0) {
            *selected_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int out_count = 0;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int32_t *base = (const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
        vint32m1_t lsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(lsb, 0, vl);
        vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vl);
        vbool32_t m_ge3 = __riscv_vmsge_vx_i32m1_b32(vx, 3, vl);

        vbool32_t m_work = __riscv_vmand_mm_b32(m_ge3, m_odd, vl);
        for (int d = 3; d <= 46340; d += 2) {
            int dd = d * d;
            vbool32_t m_ge_dd = __riscv_vmsge_vx_i32m1_b32(vx, dd, vl);
            vbool32_t m_need = __riscv_vmand_mm_b32(m_work, m_ge_dd, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_need, m_div0, vl);
            m_work = __riscv_vmand_mm_b32(m_work, __riscv_vmnot_m_b32(m_hit, vl), vl);
        }

        vbool32_t mprime = __riscv_vmor_mm_b32(m_eq2, m_work, vl);
        mprime = __riscv_vmand_mm_b32(mprime, m_ge2, vl);

        size_t nprime = __riscv_vcpop_m_b32(mprime, vl);
        if (nprime) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vx, mprime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(selected + out_count), packed, nprime);
            out_count += (int)nprime;
        }

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vx, 0, vl);
        vint64m2_t term = __riscv_vmv_v_x_i64m2(0, vl);
        term = __riscv_vmerge_vvm_i64m2(term, v64, mprime, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    if (selected_sum != 0) {
        *selected_sum = sum;
    }

    return out_count;
}
