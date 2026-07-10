/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1077
 * Dataset record id: teacher::codenet_25fcf54675f35ae6_simple_seed::grounded_direct_v1
 * sample_id: codenet_25fcf54675f35ae6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void isPrime(const int *x, int n, int *out){
    for(int i = 0; i < n; ++i){
        int v = x[i];
        int prime = v > 1;
        for(int d = 2; d * d <= v; ++d){
            prime = prime && (v % d != 0);
        }
        out[i] = prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void isPrime(const int *x, int n, int *out)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t m_prime = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);

        const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        const vbool32_t m_even_gt2 =
            __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_eq2, vl), vl);
        const vbool32_t m_composite = __riscv_vmand_mm_b32(m_prime, m_even_gt2, vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_composite, vl), vl);

        for (int d = 3;; d += 2) {
            const int64_t dd64 = (int64_t)d * (int64_t)d;
            if (dd64 > 0x7fffffffLL) {
                break;
            }

            const int32_t dd = (int32_t)dd64;
            const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, dd, vl);
            const vbool32_t m_need = __riscv_vmand_mm_b32(m_prime, m_ge, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t m_hit = __riscv_vmand_mm_b32(m_need, m_div0, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_hit, vl), vl);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prime, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
