/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3007
 * Dataset record id: teacher::codenet_6fa72ab66bc3b347_variant_a::grounded_direct_v1
 * sample_id: codenet_6fa72ab66bc3b347_variant_a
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
int reduce_stride_primes(const int *input, int count, int stride, int threshold, int *prefix_prime_count) {
    if (!input || !prefix_prime_count || count <= 0 || stride <= 0) {
        return 0;
    }

    int reduction = 0;
    int running_primes = 0;

    for (int i = 0; i < count; ++i) {
        int v = input[i * stride];
        int is_prime = (v > 1);

        for (int d = 2; is_prime && (long long)d * (long long)d <= (long long)v; ++d) {
            if (v % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            running_primes += 1;
            reduction += v;
        } else if (v > threshold) {
            reduction -= (v - threshold);
        } else {
            reduction += (threshold - v);
        }

        prefix_prime_count[i] = running_primes;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_primes(const int *input, int count, int stride, int threshold, int *prefix_prime_count)
{
    if (!input || !prefix_prime_count || count <= 0 || stride <= 0) {
        return 0;
    }

    int running_primes = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vv =
            __riscv_vlse32_v_i32m1((const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vbool32_t mprime = __riscv_vmsgt_vx_i32m1_b32(vv, 1, vl);

        vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vv, 2, vl);
        vint32m1_t vrem2 = __riscv_vrem_vx_i32m1(vv, 2, vl);
        vbool32_t mdiv2 = __riscv_vmseq_vx_i32m1_b32(vrem2, 0, vl);
        vbool32_t meven_comp = __riscv_vmand_mm_b32(mgt2, mdiv2, vl);
        mprime = __riscv_vmandn_mm_b32(mprime, meven_comp, vl);

        for (int d = 3;; d += 2) {
            int d2 = d * d;
            vbool32_t mcheck = __riscv_vmsge_vx_i32m1_b32(vv, d2, vl);
            mcheck = __riscv_vmand_mm_b32(mcheck, mprime, vl);
            if (__riscv_vcpop_m_b32(mcheck, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vv, d, vl);
            vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            mdiv = __riscv_vmand_mm_b32(mdiv, mcheck, vl);
            mprime = __riscv_vmandn_mm_b32(mprime, mdiv, vl);
        }

        vint32m1_t vthr = __riscv_vmv_v_x_i32m1(threshold, vl);
        vint32m1_t vthr_minus_v = __riscv_vsub_vv_i32m1(vthr, vv, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vthr_minus_v, vv, mprime, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        vuint32m1_t vio = __riscv_viota_m_u32m1(mprime, vl);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vflag_u = __riscv_vmerge_vxm_u32m1(vzero_u, 1u, mprime, vl);
        vuint32m1_t vprefix = __riscv_vadd_vx_u32m1(vio, (uint32_t)running_primes, vl);
        vprefix = __riscv_vadd_vv_u32m1(vprefix, vflag_u, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(prefix_prime_count + i), vprefix, vl);

        running_primes += (int)__riscv_vcpop_m_b32(mprime, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
